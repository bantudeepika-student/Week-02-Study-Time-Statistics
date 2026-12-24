from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(exist_ok=True)
hours = np.array([1, 1.5, 2, 2.5, 3, 3.5, 4, 5], dtype=float)
marks = np.array([42, 48, 55, 62, 68, 74, 81, 88], dtype=float)

def correlation(x, y):
    if np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])

def stats(x, y):
    return {
        "mean": np.mean(x), "median": np.median(x),
        "population variance": np.var(x, ddof=0),
        "sample variance": np.var(x, ddof=1),
        "population std": np.std(x, ddof=0),
        "sample std": np.std(x, ddof=1),
        "dot product": np.dot(x, y),
        "population covariance": np.cov(x, y, ddof=0)[0, 1],
        "sample covariance": np.cov(x, y, ddof=1)[0, 1],
        "correlation": correlation(x, y),
    }

# Single weight, no intercept. Scale inputs and targets to smaller units.
x, y = hours / 5, marks / 100
def loss(w):
    return float(np.mean((w*x-y)**2))
def gradient(w):
    return float(2*np.mean(x*(w*x-y)))

lines = []
def log(s):
    print(s)
    lines.append(s)

outlier = hours.copy()
outlier[-1] = 25
constant = np.full(8, 5.0)
normal = stats(hours, marks)
for label, values in [("Normal", hours), ("Outlier", outlier), ("Constant", constant)]:
    log(label)
    for key, value in stats(values, marks).items():
        log(f"  {key}: " + ("undefined (zero standard deviation)" if value is None else f"{value:.6f}"))

history = []
rates = [0.01, 0.1, 0.5]
fig, ax = plt.subplots()
for rate in rates:
    w = 0.0
    losses = [loss(w)]
    history.append([rate, 0, w, losses[0]])
    for i in range(1, 101):
        w -= rate * gradient(w)
        losses.append(loss(w))
        history.append([rate, i, w, losses[-1]])
    log(f"Rate {rate}: initial loss {losses[0]:.6f}, step 1 loss {losses[1]:.6f}, final loss {losses[-1]:.6f}, final weight {w:.6f}")
    ax.plot(range(101), losses, label=f"rate = {rate}")
ax.set(xlabel="Iteration", ylabel="Mean squared error", title="Gradient descent: loss vs iteration")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "gradient_descent_loss.png", dpi=160)
plt.close(fig)
with (OUT / "gradient_descent_history.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["learning_rate", "iteration", "weight", "loss"])
    writer.writerows(history)

# Independent checks; report observed values rather than assuming success.
tests = []
def check(case, inp, expected, actual, passed):
    tests.append([case, inp, str(expected), str(actual), "PASS" if passed else "FAIL"])
def numeric(case, inp, expected, actual):
    check(case, inp, expected, f"{actual:.9f}", np.isclose(expected, actual, rtol=1e-9, atol=1e-9))
numeric("T01", "normal mean", 22.5/8, normal["mean"])
numeric("T02", "normal population variance", 12.46875/8, normal["population variance"])
numeric("T03", "first step weight, rate 0.1", 0.1*2*np.mean((hours/5)*(marks/100)), 0.0-0.1*gradient(0))
check("T04", "constant vector", "undefined correlation", correlation(constant, marks), correlation(constant, marks) is None)
check("T05", "outlier 5 -> 25", "mean and variance increase; median unchanged",
      f'mean={np.mean(outlier):.6f}, variance={np.var(outlier):.6f}, median={np.median(outlier):.6f}',
      np.mean(outlier)>np.mean(hours) and np.var(outlier)>np.var(hours) and np.median(outlier)==np.median(hours))
for rate in rates:
    ls = [row[3] for row in history if row[0] == rate]
    check(f"GD-{rate}", f"rate={rate}, 100 steps", "loss non-increasing",
          f"{ls[0]:.6f} -> {ls[-1]:.6f}", bool(np.all(np.diff(ls)<=1e-12)))
with (OUT / "test_report.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["case_id", "input", "expected_behavior", "actual_behavior", "result"])
    writer.writerows(tests)
log("Tests: " + str(sum(t[-1]=="PASS" for t in tests)) + "/" + str(len(tests)) + " passed")
(OUT / "actual_output.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
