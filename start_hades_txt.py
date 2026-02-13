import os
import argparse
import time
import numpy as np
from hades import judge, Hades
from hades import gen, misc
from hades.misc import plot, plot_filt
from hades.gen import venus, sphere_2d
from matplotlib import pyplot as plt

# Create output folder if it doesn't exist
os.makedirs('output_txt', exist_ok=True)

parser = argparse.ArgumentParser(description="Run HADes on a point cloud text file.")
parser.add_argument(
    "input_file",
    type=str,
    help="Path to a text file with point coordinates (x y z or x,y,z).",
)
parser.add_argument(
    "--delimiter",
    type=str,
    default=None,
    help="Delimiter for the input file (default: auto-detect whitespace).",
)
parser.add_argument("--r-min", type=float, default=0.05, help="Minimum radius.")
parser.add_argument("--r-max", type=float, default=0.15, help="Maximum radius.")
parser.add_argument("--t", type=float, default=0.9, help="PCA threshold (pca_thr).")
parser.add_argument("--t-min", type=float, default=0.7, help="Minimum PCA threshold.")
parser.add_argument("--t-max", type=float, default=0.9, help="Maximum PCA threshold.")
parser.add_argument("--r-steps", type=int, default=5, help="Grid steps for r.")
parser.add_argument("--t-steps", type=int, default=3, help="Grid steps for t.")
parser.add_argument(
    "--witness-prop",
    type=float,
    default=0.1,
    help="Proportion of points used as witnesses/probes.",
)
parser.add_argument(
    "--no-manifold-check",
    action="store_true",
    help="Disable manifold-hypothesis shortcut in prediction.",
)
args = parser.parse_args()

X = np.loadtxt(args.input_file, delimiter=args.delimiter)
start_time = time.perf_counter()

verdict = judge(
    X,
    search_range={"r": (args.r_min, args.r_max), "t": (args.t_min, args.t_max)},
    search_res={"r": args.r_steps, "t": args.t_steps},
    witness_prop=args.witness_prop,
)

# Re-run with best hyperparameters to allow optional manifold check toggle
best_hp = verdict.get("best_hp")
if best_hp is not None:
    clf = Hades()
    clf.fit(X, hp=[best_hp], probe_prop=args.witness_prop)
    verdict["score"] = clf.score_samples(X)
    verdict["label"] = clf.predict(
        X, use_manifold_hypothesis=not args.no_manifold_check
    )

plot(X, c=verdict['score'], show=False)

singular_count = int(np.sum(verdict["label"]))
plt.title(f"Singular count: {singular_count}")
base_name = os.path.splitext(os.path.basename(args.input_file))[0]
plt.savefig(f'output_txt/{base_name}_plot_score.pdf', dpi=150, bbox_inches='tight')
plt.close()

plot_filt(X, verdict['label'], show=False)
plt.savefig(f'output_txt/{base_name}_plot_filt.pdf', dpi=150, bbox_inches='tight')
plt.close()


elapsed_seconds = time.perf_counter() - start_time
print(f"Runtime: {elapsed_seconds:.2f} seconds")
