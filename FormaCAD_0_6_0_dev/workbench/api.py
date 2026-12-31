"""Local-first independently licensed product surface, with revision and solver APIs."""

from __future__ import annotations
import base64, logging, os, time, uuid
from dataclasses import asdict
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, Request
from fastapi.responses import Response, JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from kernels import VERSION

from .core import Store, InputError, ConflictError, require, clean
from .industry import profiles, example
from .science import invoke, compare, request_promotion, ROUTES
from .compliance import COUNTRIES
from .collaboration import AccessDenied
from .failures import ServiceUnavailable

ROOT = Path(__file__).resolve().parents[1]


def application(product: Literal["cad", "cam"]):
    require(product in ("cad", "cam"), "Invalid product")
    app = FastAPI(title=f"{product.upper()} Lab", version=VERSION)
    db = Store(Path(os.environ.get("CADCAM_DATA_DIR", str(ROOT / "data"))) / f"{product}.sqlite3")

    @app.exception_handler(InputError)
    async def invalid(request, exc):
        return JSONResponse({"error": str(exc)}, status_code=409 if isinstance(exc, ConflictError) else 422)

    @app.exception_handler(ServiceUnavailable)
    async def unavailable(request, exc):
        return JSONResponse(
            {"error": str(exc), "retryable": exc.retryable}, status_code=exc.http_status, headers={"Retry-After": "15"}
        )

    @app.exception_handler(KeyError)
    async def missing(request, exc):
        return JSONResponse({"error": f"Missing required key {str(exc)[:100]}"}, status_code=422)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        rid = uuid.uuid4().hex
        started = time.monotonic()
        size = request.headers.get("content-length")
        if size:
            try:
                length = int(size)
                if length < 0:
                    raise ValueError
            except ValueError:
                return JSONResponse({"error": "Invalid Content-Length"}, status_code=400)
            if length > 24_000_000:
                return JSONResponse({"error": "Request too large"}, status_code=413)
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            origin = request.headers.get("origin")
            if origin and origin not in {
                "http://127.0.0.1:8765",
                "http://localhost:8765",
                "http://127.0.0.1:8766",
                "http://localhost:8766",
            }:
                return JSONResponse({"error": "Cross-origin mutation blocked"}, status_code=403)
        try:
            response = await call_next(request)
        except Exception:
            logging.getLogger("workbench.api").exception("Unhandled request failure product=%s id=%s", product, rid)
            response = JSONResponse({"error": "Internal engineering service error", "request_id": rid}, status_code=500)
        response.headers["X-Request-ID"] = rid
        logging.getLogger("workbench.api").info(
            "request product=%s method=%s status=%s duration_ms=%.2f id=%s",
            product,
            request.method,
            response.status_code,
            (time.monotonic() - started) * 1000,
            rid,
        )
        return response

    @app.get("/api/product")
    def product_info():
        return {
            "product": product,
            "version": VERSION,
            "standalone": True,
            "country_keys": COUNTRIES,
            "source_routes": list(ROUTES),
            "status": "development preview; not industrially qualified",
        }

    @app.get("/api/industries")
    def industries():
        return profiles()

    @app.get("/api/example/{i}")
    def demonstrator(i: int):
        row = example(i)
        project = row[product]
        if product == "cam":
            from .program import with_defaults

            project = {**with_defaults(project), "part": row["cad"]}
        return {"profile": row["profile"], "project": project, "scope": row["scope"]}

    @app.get("/api/projects")
    def list_projects():
        return db.list(product)

    @app.get("/api/projects/{pid}")
    def load_project(pid: str, revision: int | None = None):
        return asdict(db.load(product, pid, revision))

    @app.post("/api/projects")
    def save_project(body: dict):
        data = body["data"]
        if product == "cad":
            from .cad import build

            build(data["features"], data.get("parameters"))
        else:
            from .program import plan_program
            from .turning_plan import plan_turning

            plan = plan_turning(data) if data.get("kind") == "turning" else plan_program(data)
            failed = [o for o in plan["operations"] if o["error"]]
            require(not failed, f"Operation {failed[0]['name']}: {failed[0]['error']}" if failed else "")
        return asdict(db.save(product, data, body.get("id"), body.get("expected", 0)))

    @app.get("/api/solve/example/{route}")
    def solver_example(route: str):
        from .route_examples import ROUTE_EXAMPLES
        from .structural_routes import PREFIX

        if route.startswith(PREFIX):
            return invoke("structures.example", {"route": route})["result"]
        require(route in ROUTE_EXAMPLES, "No example for this route")
        return ROUTE_EXAMPLES[route][1]

    @app.post("/api/solve")
    def solve(body: dict):
        return invoke(body["route"], body.get("params", {}), opt_in=body.get("opt_in", False))

    @app.post("/api/promote")
    def promote(body: dict):
        return clean(request_promotion(**body))

    @app.post("/api/compare")
    def comparison(body: dict):
        return clean(compare(**body))

    from . import advanced, models, model_service, operations, intelligence
    from .pdm import PDM

    pdm = PDM(Path(os.environ.get("CADCAM_DATA_DIR", str(ROOT / "data"))) / "engineering_pdm.sqlite3")

    @app.get("/api/upgrade/catalogue")
    def upgrade_catalogue():
        from .upgrade import catalogue

        return catalogue(product)

    @app.get("/api/upgrade/industry")
    def upgrade_industries():
        from .sector_upgrade import catalogue

        return catalogue(product)

    @app.get("/api/upgrade/industry/{industry}")
    def upgrade_industry(industry: int):
        from .sector_upgrade import profile

        return profile(industry, product)

    @app.get("/api/upgrade/example/{kind}/{industry}")
    def upgrade_example(kind: str, industry: int):
        require(kind in ("cad", "cam"), "Invalid example kind")
        return example(industry)[kind]

    @app.post("/api/upgrade/run")
    def run_upgrade(body: dict):
        from .upgrade import pipeline

        require("product" not in body, "Product is fixed by the installed SKU")
        return clean(pipeline(product, **body))

    @app.post("/api/machine-qualification")
    def machine_qualification(body: dict):
        from .machine_qualification import evaluate

        require(product == "cam", "Machine qualification is available in CAM only")
        require(
            set(body) <= {"plan", "measurements", "review"} and "plan" in body and "measurements" in body,
            "Invalid evidence screening payload",
        )
        return evaluate(**body)

    @app.post("/api/benchmark/{industry}")
    def run_benchmark(industry: int, body: dict):
        from .benchmark_maturity import run

        require(set(body) == {"envelope"}, "Invalid benchmark payload")
        return run(product, industry, body["envelope"])

    @app.post("/api/clause-screen/{industry}")
    def run_clause_screen(industry: int, body: dict):
        from .clause_screen import evaluate

        require(set(body) == {"metrics", "packs", "candidate_binding"}, "Invalid clause screening payload")
        return evaluate(product, industry, **body)

    @app.get("/api/sector-execution/{industry}")
    def sector_capabilities(industry: int):
        from .sector_execution import capabilities

        return capabilities(product, industry)

    @app.post("/api/sector-execution/{industry}/{operation}")
    def sector_execute(industry: int, operation: str, body: dict):
        from .sector_execution import execute

        return execute(product, industry, operation, body)

    @app.get("/api/competitive-gaps")
    def competitive_gaps():
        from .competitive_gaps import catalogue

        return catalogue(product)

    @app.post("/api/model/select")
    def select_calculation(body: dict):
        """Core calculation, or an upgrader that is measurably better."""
        from .model_selector import select_model

        return select_model(**body)

    @app.get("/api/pipeline")
    def pipeline_catalogue():
        """State of the pipeline for every workflow of this product."""
        from . import model_pipeline

        return model_pipeline.catalogue(product)

    @app.post("/api/pipeline/{operation}")
    def pipeline_run(operation: str, body: dict):
        """Any workflow: core, rule for exact models, upgrade, evidence, selector, release state."""
        from . import model_pipeline

        return model_pipeline.run(product, operation, **body)

    @app.get("/api/workflows")
    def workflows():
        return operations.catalogue(product)

    @app.get("/api/workflows/{operation}/example")
    def workflow_example(operation: str):
        return operations.example(product, operation)

    @app.post("/api/workflows/{operation}")
    def workflow_execute(operation: str, body: dict):
        return operations.execute(product, operation, body)

    @app.get("/api/ai/layers")
    def layers():
        return intelligence.catalog()

    @app.get("/api/pdm")
    def pdm_list(kind: str | None = None):
        return pdm.list(kind)

    @app.post("/api/pdm/revision")
    def pdm_revision(body: dict):
        return pdm.new_revision(**body)

    @app.get("/api/pdm/audit")
    def pdm_audit():
        return pdm.audit_check()

    @app.get("/api/pdm/{artifact_id}")
    def pdm_get(artifact_id: str, revision: int | None = None):
        return pdm.get(artifact_id, revision)

    @app.get("/api/pdm/{artifact_id}/{revision}/impact")
    def pdm_impact(artifact_id: str, revision: int):
        return pdm.impact(artifact_id, revision)

    @app.post("/api/pdm/transition")
    def pdm_transition(body: dict):
        return pdm.transition(**body)

    @app.get("/api/models")
    def stored_models(words: str = "", discipline: str = "", offset: int = 0, limit: int = 25):
        return model_service.search(words, discipline, offset, limit)

    @app.get("/api/health")
    def solver_health():
        return model_service.health()

    from .solver_depth import DepthStore, catalogue as depth_catalogue

    depth = DepthStore(Path(os.environ.get("CADCAM_DATA_DIR", str(ROOT / "data"))) / f"{product}_depth.sqlite3")

    @app.get("/api/solver-depth/catalogue")
    def solver_depth_catalogue():
        return depth_catalogue()

    @app.post("/api/solver-depth/jobs")
    def create_depth_job(body: dict):
        require(
            {"family", "problem"} <= set(body) <= {"family", "problem", "atol", "rtol"}, "Invalid depth specification"
        )
        return depth.create(**body)

    @app.get("/api/solver-depth/jobs/{job_id}")
    def load_depth_job(job_id: str):
        return depth.load(job_id)

    @app.get("/api/solver-depth/jobs/{job_id}/history")
    def depth_history(job_id: str, offset: int = 0, limit: int = 50):
        return depth.history(job_id, offset, limit)

    @app.post("/api/solver-depth/jobs/{job_id}/advance")
    def advance_depth_job(job_id: str, body: dict):
        require(
            {"expected_version"} <= set(body) <= {"expected_version", "stages", "work_budget", "max_dps"},
            "Invalid depth advance parameters",
        )
        return depth.advance(job_id, **body)

    from .collaboration import Collaboration, read_plm_package
    from .shop_workflow import ShopFloor

    data_dir = Path(os.environ.get("CADCAM_DATA_DIR", str(ROOT / "data")))
    team = Collaboration(data_dir / "collaboration.sqlite3")

    def token_of(request: Request):
        h = request.headers.get("authorization", "")
        require(h.startswith("Bearer "), "Login required")
        return h[7:]

    @app.exception_handler(AccessDenied)
    async def denied(request, exc):
        return JSONResponse({"error": str(exc)}, status_code=403)

    @app.post("/api/team/bootstrap")
    def team_bootstrap(body: dict):
        return team.bootstrap(body["user"], body["password"])

    @app.post("/api/team/login")
    def team_login(body: dict):
        return team.login(body["user"], body["password"])

    TEAM = {
        "logout": team.logout,
        "member": team.member,
        "add_user": team.add_user,
        "lock_user": team.lock_user,
        "set_role": team.set_role,
        "save": team.save,
        "load": team.load,
        "branch": team.branch,
        "merge": team.merge,
        "approve": team.approve,
        "release": team.release,
        "plm_package": team.plm_package,
    }

    @app.post("/api/team/{action}")
    def team_action(action: str, body: dict, request: Request):
        """Fixed list of actions; the caller is identified by the login token only."""
        require(action in TEAM or action in ("backup", "read_plm_package"), "Unknown team action")
        if action == "read_plm_package":
            return clean(read_plm_package(**body))
        token = token_of(request)
        if action == "backup":
            r = team.backup(token, data_dir / f"backup-{uuid.uuid4().hex}.sqlite3")
            return {"file": Path(r["file"]).name, "sha256": r["sha256"]}
        import inspect

        require("token" not in body, "Send the token in the Authorization header")
        try:
            inspect.signature(TEAM[action]).bind(token, **body)
        except TypeError as exc:
            raise InputError("Missing or unknown team parameters") from exc
        return clean(TEAM[action](token, **body))

    if product == "cam":
        floor = ShopFloor(data_dir / "shopfloor.sqlite3")

        def floor_key():
            """signing key of production records; created once, readable by the service account only"""
            f = data_dir / "shopfloor.key"
            try:
                fd = os.open(f, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, "wb") as h:
                    h.write(os.urandom(32))
            except FileExistsError:
                pass
            return f.read_bytes()

        @app.post("/api/shopfloor/{action}")
        def shopfloor(action: str, body: dict, request: Request):
            """User and roles come from the login, never from the message."""
            body = dict(body)
            tenant, project = body.pop("tenant"), body.pop("project")
            who = team.member(token_of(request), tenant, project)
            u, r = who["user"], who["roles"]
            k = floor_key()
            o = f"{tenant}/{project}/{body['order']}" if "order" in body else None
            require(all("/" not in str(x) for x in (tenant, project)), "Invalid project name")
            if action == "publish":
                require("quality" in r or "admin" in r, "Quality role needed")
                t = dict(body["template"])
                t["id"] = f"{tenant}/{project}/{t['id']}"
                return clean(floor.publish(t))
            if action == "start":
                require(set(r) & {"manufacturing", "admin", "operator"}, "Not allowed to start orders")
                return clean(
                    floor.start(o, f"{tenant}/{project}/{body['template']}", body["serial"], body["inputs"], k)
                )
            if action == "begin":
                return clean(floor.begin(o, body["step"], u, r, k, body.get("program_sha256")))
            if action == "finish":
                return clean(floor.finish(o, body["step"], u, r, body.get("values", {}), k, body.get("decision")))
            if action == "disposition":
                return clean(floor.disposition(o, body["step"], u, r, body["decision"], body["reason"], k))
            if action == "status":
                return clean(floor.status(o))
            if action == "history":
                return clean(floor.history(o, k))
            raise InputError("Unknown shop-floor action")

    @app.post("/api/user-model")
    def user_model(body: dict):
        return models.run_model(body)

    @app.post("/api/surrogate")
    def surrogate(body: dict):
        return advanced.surrogate_fit(**body)

    @app.post("/api/metrology")
    def metrology(body: dict):
        return advanced.metrology(**body)

    from .scene import model_scene

    @app.post("/api/scene")
    def scene(body: dict):
        return clean(model_scene(body))

    @app.post("/api/document/{fmt}")
    def imported_document(fmt: str, body: dict):
        """A STEP, IGES or BREP solid as the first feature of a new document."""
        import hashlib
        from .industrial_geometry import native_document

        try:
            raw = base64.b64decode(body["base64"], validate=True)
        except ValueError as exc:
            raise InputError("The file could not be read") from exc
        return {
            "name": str(body.get("name", "Imported part"))[:120],
            **native_document(body["base64"], hashlib.sha256(raw).hexdigest(), fmt.upper())["document"],
        }

    if product == "cad":
        from . import cad, drafting, handoff

        @app.post("/api/handoff")
        def make_handoff(body: dict):
            return handoff.create_handoff(**body)

        @app.post("/api/drawing")
        def drawing(body: dict):
            raw = drafting.drawing(body["document"], body["z"])
            return Response(
                raw, media_type="application/dxf", headers={"Content-Disposition": "attachment; filename=section.dxf"}
            )

        @app.post("/api/features")
        def features(body: dict):
            return advanced.recognize_features(body)

        @app.post("/api/section")
        def section(body: dict):
            return advanced.section(**body)

        @app.post("/api/evaluate")
        def evaluate(body: dict):
            return cad.evaluate(body)

        @app.post("/api/assembly")
        def assembly(body: dict):
            return cad.assembly(body["parts"])

        @app.post("/api/sketch")
        def sketch(body: dict):
            return cad.solve_sketch(body["points"], body["constraints"])

        @app.post("/api/export/{fmt}")
        def export(fmt: str, body: dict):
            return Response(
                cad.exchange_export(body, fmt.upper()),
                media_type="application/octet-stream",
                headers={"Content-Disposition": f"attachment; filename=part.{fmt.lower()}"},
            )

        @app.post("/api/import/{fmt}")
        def import_model(fmt: str, body: dict):
            return cad.exchange_import(base64.b64decode(body["base64"], validate=True), fmt.upper())
    else:
        from . import cam, program

        @app.post("/api/program")
        def make_program(body: dict):
            return program.plan_program(**body)

        @app.post("/api/program/verify")
        def check_program(body: dict):
            return program.verify_program(**body)

        @app.post("/api/program/select")
        def select_program(body: dict):
            from .program_selector import select_program

            return select_program(**body)

        @app.post("/api/program/propose")
        def propose_program(body: dict):
            return program.propose_job(**body)

        from .twin_api import add_twin_routes

        add_twin_routes(app, team, token_of, data_dir)

        @app.post("/api/cutting/shop-values")
        def values_of_the_shop(body: dict):
            """Cutting data learned from the jobs stored here; the jobs never come from the message."""
            from . import model_pipeline

            require(set(body) <= {"material_key", "diameter_mm", "finish"}, "Invalid request for shop values")
            jobs = [db.load(product, r["id"]).data for r in db.list(product)[:2000]]
            return model_pipeline.run(product, "cam.shop_values", {**body, "jobs": jobs})

        @app.post("/api/surface")
        def surface(body: dict):
            return advanced.surface_raster(**body)

        @app.post("/api/turning")
        def turning(body: dict):
            return advanced.turning(**body)

        @app.post("/api/nesting")
        def nesting(body: dict):
            return advanced.nest_rectangles(**body)

        @app.post("/api/assignment")
        def assignment(body: dict):
            return advanced.machine_assignment(**body)

        @app.post("/api/evaluate")
        def evaluate(body: dict):
            return clean(cam.path_plan(body))

        @app.post("/api/stock")
        def stock(body: dict):
            plan = cam.path_plan(body["job"])
            return cam.stock_preview(body["job"], plan, body.get("cell_mm", 1))

        @app.post("/api/inspection")
        def inspect(body: dict):
            return cam.inspection(body["characteristics"], body["measurements"])

    static = ROOT / "web"
    if static.exists():
        app.mount("/assets", StaticFiles(directory=static), name="assets")

        @app.get("/", response_class=HTMLResponse)
        def index():
            return (static / "index.html").read_text()

    return app
