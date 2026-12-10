"""Test Python script



Run it from the repository folder: uv run python run_batch.py
"""
import json
import os
import time
from collections import Counter

from alchemy_dashboard.simulation import run_experiment

# Reduction, size, and seed cutoffs
REDUCTION_CUTOFFS = [50, 150, 500, 1500, 5000] #run reduc cutoffs 50,150,500,1500,5000
SIZE_CUTOFFS = [128, 1024, 8192]
SEEDS = range(1, 11)  

# Settings for every run
SETTINGS = {
    "generator_type": "Fontana",
    "total_collisions": 1_000_000,
    "polling_frequency": 10_000,
    "initial_expression_count": 1000,
    "abs_low": 0.1, "abs_high": 0.5,
    "app_low": 0.2, "app_high": 0.6,
    "min_depth": 3, "max_depth": 5,
    "max_free_vars": 6,
    "free_variable_probability": 0.25,
    "reduce_to_normal_form": True,
    "discard_copy_actions": True,
    "discard_identity": True,
    "discard_free_variable_expressions": True,
    "maintain_constant_population_size": True,
    "discard_parents": False,
}

OUTPUT_FOLDER = "results"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

for reduction in REDUCTION_CUTOFFS:
    for size in SIZE_CUTOFFS:
        for seed in SEEDS:
            name = f"R{reduction}_S{size}_seed{seed}"
            path = os.path.join(OUTPUT_FOLDER, name + ".json")
            if os.path.exists(path):
                print(f"{name}: already done, skipping")
                continue

            # configurations
            config = dict(SETTINGS, reduction_cutoff=reduction, size_cutoff=size, random_seed=seed)

            start = time.time()
            result = run_experiment(config)
            seconds = time.time() - start

            # in the format of the dashboard export
            metrics = result["metrics"]
            final = metrics[-1]
            saved = {
                "name": name,
                "random_seed": seed,
                "total_collisions": config["total_collisions"],
                "polling_frequency": config["polling_frequency"],
                "run_seconds": seconds,
                "last_collision_number": final["collision_number"],
                "initial_expression_counts": [{"expression": e, "count": n}
                                              for e, n in Counter(result["initial_expressions"]).items()],
                "final_state_counts": [{"expression": e, "count": n}
                                       for e, n in Counter(final["expressions"]).most_common()],
                "collisions_data": {"experiment_history": {
                    str(m["collision_number"]): {"entropy": m["entropy"],
                                                 "unique_expressions": m["unique_expressions"],
                                                 "successful_reactions": m["successful_reactions"]}
                    for m in metrics}},
            }
            with open(path, "w", encoding="utf-8") as f:
                json.dump(saved, f)

            success_rate = final["successful_reactions"] / final["collision_number"]
            print(f"{name}: done in {seconds:.0f} s, success {success_rate:.1%}")
