"""Digital twin: reading of data in three forms, refusals, storage behind the login, and plan against reality."""

import http.server
import threading

import pytest
from fastapi.testclient import TestClient

from workbench.api import application
from workbench.cam_studio_flows import example_part
from workbench.core import InputError
from workbench.part_plan import plan_part
from workbench.cutting_data import MATERIALS
from workbench.twin_compare import drill_power, simulated_machine, twin_compare
from workbench.twin_data import check_address, fetch, read_csv, read_mtconnect, read_samples

MTCONNECT = """<MTConnectStreams xmlns="urn:mtconnect.org:MTConnectStreams:1.3"><Streams><DeviceStream name="M1">
<ComponentStream component="Linear" name="X"><Samples>
<Position sequence="3" timestamp="2026-03-01T10:00:00Z" subType="ACTUAL">1.5</Position>
<Position sequence="7" timestamp="2026-03-01T10:00:02Z" subType="ACTUAL">2.5</Position>
<Position sequence="8" timestamp="2026-03-01T10:00:02Z" subType="COMMANDED">9</Position></Samples></ComponentStream>
<ComponentStream component="Rotary" name="S"><Samples><Load sequence="4" timestamp="2026-03-01T10:00:01Z">33</Load></Samples></ComponentStream>
<ComponentStream component="Path" name="path"><Samples><PathFeedrate sequence="5" timestamp="2026-03-01T10:00:01Z">10</PathFeedrate></Samples>
<Events><Execution sequence="2" timestamp="2026-03-01T10:00:00Z">ACTIVE</Execution><Execution sequence="9" timestamp="2026-03-01T10:00:03Z">INTERRUPTED</Execution></Events></ComponentStream>
</DeviceStream></Streams></MTConnectStreams>"""


@pytest.fixture(scope="module")
def job():
    return {**plan_part(example_part()), "machine_model": {"type": "mill3"}}


def test_mtconnect_values_are_joined_by_their_time():
    rows = read_mtconnect(MTCONNECT)
    assert [r["time"] - rows[0]["time"] for r in rows] == [0, 1, 2, 3]
    assert (
        rows[1]["axes"] == {"X": 1.5}
        and rows[1]["load"] == 33
        and rows[1]["feed"] == 600
        and rows[1]["state"] == "running"
    )
    assert rows[2]["axes"] == {"X": 2.5} and rows[3]["state"] == "stopped"
    for bad in ("<a/>", "no xml", '<!DOCTYPE a [<!ENTITY b "c">]><MTConnectStreams/>'):
        with pytest.raises(InputError):
            read_mtconnect(bad)


def test_csv_with_different_marks_and_clear_errors():
    a = read_csv("Time,X_mm,Spindle_Load,Execution\n1,2.5,40,ACTIVE\n0,1.5,30,STOPPED\n")
    assert [r["time"] for r in a] == [0, 1] and a[1]["load"] == 40 and a[0]["state"] == "stopped"
    b = read_csv("time;X;load\n0;1,5;30,5\n")
    assert b[0]["axes"] == {"X": 1.5} and b[0]["load"] == 30.5
    with pytest.raises(InputError, match="Line 3"):
        read_csv("time,X\n0,1\n1,abc\n")
    with pytest.raises(InputError, match="named time"):
        read_csv("X,load\n1,2\n")


def test_readings_are_checked():
    assert read_samples([{"time": 1, "axes": {"X": 1}, "load": 20}])[0]["state"] == "running"
    for row in (
        {"axes": {}},
        {"time": 1, "axes": {"Q": 1}},
        {"time": 1, "load": -5},
        {"time": 1, "state": "go"},
        {"time": 1, "command": "M3"},
    ):
        with pytest.raises(InputError):
            read_samples([row])
    with pytest.raises(InputError, match="1 to 2000"):
        read_samples([{"time": 1}] * 2001)


@pytest.mark.parametrize(
    "address",
    [
        "file:///etc/passwd",
        "ftp://a/b",
        "gopher://a",
        "http://user:pw@localhost/",
        "http://169.254.169.254/latest",
        "/etc/passwd",
        "http://",
    ],
)
def test_other_addresses_are_refused(address):
    with pytest.raises(InputError):
        check_address(address)


class _Machine(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/away":
            self.send_response(302)
            self.send_header("Location", "http://127.0.0.1:1/")
            self.end_headers()
            return
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"x" * 3_000_000 if self.path == "/big" else MTCONNECT.encode())

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def agent():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Machine)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def test_reading_from_an_address_has_limits(agent):
    assert "MTConnectStreams" in fetch(agent + "/current")
    with pytest.raises(InputError, match="larger than 2 MB"):
        fetch(agent + "/big")
    with pytest.raises(InputError, match="not followed"):
        fetch(agent + "/away")
    with pytest.raises(InputError, match="does not answer"):
        fetch("http://127.0.0.1:9/")


def test_storing_readings_needs_a_login(agent, tmp_path, monkeypatch):
    monkeypatch.setenv("CADCAM_DATA_DIR", str(tmp_path))
    with TestClient(application("cam")) as c:
        body = {"machine": "Mill 1", "samples": [{"time": 1, "axes": {"X": 1}}, {"time": 2, "axes": {"X": 2}}]}
        assert c.post("/api/twin/push", json=body).status_code == 422 and c.get("/api/twin/Mill 1").status_code == 422
        user = {"user": "tester", "password": "only-for-this-test"}
        c.post("/api/team/bootstrap", json=user)
        head = {"Authorization": f"Bearer {c.post('/api/team/login', json=user).json()['token']}"}
        assert c.post("/api/twin/push", json=body, headers=head).json()["stored"] == 2
        found = c.get("/api/twin/Mill 1", headers=head).json()
        assert [s["axes"]["X"] for s in found["samples"]] == [1, 2]
        assert c.get(f"/api/twin/Mill 1?after={found['last']}", headers=head).json()["samples"] == []
        read = {"machine": "Lathe", "address": agent + "/current"}
        assert c.post("/api/twin/address", json=read, headers=head).json()["stored"] == 4
        assert c.post("/api/twin/address", json=read, headers=head).json()["stored"] == 0
        assert (
            c.post("/api/twin/address", json={**read, "address": "file:///etc/hosts"}, headers=head).status_code == 422
        )
        # the twin only reads: no route of it changes anything on a machine
        paths = [r.path for r in c.app.routes if getattr(r, "path", "").startswith("/api/twin")]
        assert sorted(paths) == ["/api/twin/address", "/api/twin/push", "/api/twin/{machine}"]


def test_a_good_run_has_no_warnings_and_planted_faults_are_found(job):
    good = simulated_machine(job)
    assert good["simulated"] and all(s["simulated"] for s in good["samples"])
    r = twin_compare(job, good["samples"])
    assert r["simulated"] and r["warnings"] == [] and r["largest_gap_mm"] < 0.1
    assert r["real_seconds"] == pytest.approx(1.03 * r["planned_seconds"], rel=0.01)
    for fault, kind in (("position", "position"), ("load", "load"), ("stop", "stop"), ("slow", "time")):
        r = twin_compare(job, simulated_machine(job, faults=[fault])["samples"])
        assert kind in {w["kind"] for w in r["warnings"]}, fault
        others = {w["kind"] for w in r["warnings"]} - {kind, "time"}
        assert not others, (fault, others)
    shifted = twin_compare(job, simulated_machine(job, faults=["position"])["samples"])
    assert shifted["largest_gap_mm"] == pytest.approx(1.4, abs=0.05)


def test_unusable_readings_are_refused(job):
    with pytest.raises(InputError, match="at least one axis"):
        twin_compare(job, [{"time": 0, "load": 1}, {"time": 1, "load": 1}])
    with pytest.raises(InputError, match="order of their time"):
        twin_compare(job, [{"time": 2, "axes": {"X": 1}}, {"time": 1, "axes": {"X": 1}}])


def test_the_place_is_found_in_the_middle_of_a_program_and_after_a_gap(job):
    full = simulated_machine(job)["samples"]
    whole = twin_compare(job, full)
    a, b = len(full) // 3, 2 * len(full) // 3
    cut = twin_compare(job, full[a:])
    assert cut["largest_gap_mm"] < 0.1
    assert cut["planned_time"][-1] == pytest.approx(whole["planned_time"][-1], abs=0.5)
    # readings that are missing for minutes: the place is taken up again further on
    gap = twin_compare(job, full[:a] + full[b:])
    assert max(gap["gap_mm"][a + 10 :]) < 0.1
    assert gap["planned_time"][-1] == pytest.approx(whole["planned_time"][-1], abs=0.5)


def test_the_place_follows_the_true_time_of_the_program(job):
    """The simulated machine runs 3 % slower than the plan, so the true place of each reading is known."""
    r = twin_compare(job, simulated_machine(job, faults=["position"])["samples"])
    error = [abs(p - (r["planned_time"][0] + c / 1.03)) for p, c in zip(r["planned_time"], r["clock"])]
    assert max(error) < 3.0 and sorted(error)[len(error) // 2] < 0.05


def test_power_of_a_drill_by_hand():
    """Steel, 10 mm drill, 0.2 mm per turn, 1000 1/min: chip 0.1 sin 59 = 0.0857 mm, torque = kc f D^2 / 8000."""
    m = MATERIALS["steel"]
    torque = m.kc11 * 0.0857167 ** (-m.mc) * 0.2 * 100 / 8000
    assert drill_power(m, 10, 1000, 200) == pytest.approx(torque * 1000 / 9549.3, rel=1e-4)
