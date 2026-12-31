"""Extension catalogue: 20,000 engineering models (UC3501-UC23500) in 20 industry domains.

Each model = engineering application x physics archetype x design point. The 53 archetypes (archetypes.py) each carry a
numerical solver (FD / FE / RK4 / quadrature / eigen / Newton), an analytic reference for the base model and a
designated upgrade with a strength parameter. validate.py checks accuracy, convergence, the upgrade limit and the
upgrade effect for every model. The original 3,500 UC models (registry.json, UC0001-UC3500) are unchanged.

    python -m kernels.engineering.physics_models            # build registry and stubs, then validate all models
"""
