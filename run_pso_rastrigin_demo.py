
"""
Chạy demo PSO gốc + 5 biến thể trên hàm Rastrigin 2D
và in kết quả so sánh đơn giản ra màn hình.

Cách dùng:
    python run_pso_rastrigin_demo.py
"""

import numpy as np
from statistics import mean, pstdev

from rastrigin import rastrigin_2d
from pso_variants import (
    pso_basic,
    pso_inertia_decreasing,
    pso_local_best,
    pso_constriction,
    barebones_pso,
    pso_clpso,
)


def run_single_algorithm(
    algo_fn,
    algo_name: str,
    dim: int,
    lb: np.ndarray,
    ub: np.ndarray,
    num_particles: int,
    max_iter: int,
    num_runs: int,
    **kwargs,
):
    best_values = []
    all_histories = []

    for run in range(num_runs):
        seed = run  # để tái lập
        gbest_pos, gbest_fit, history = algo_fn(
            rastrigin_2d,
            dim,
            lb,
            ub,
            num_particles=num_particles,
            max_iter=max_iter,
            seed=seed,
            **kwargs,
        )
        best_values.append(gbest_fit)
        all_histories.append(history)

    # Đảm bảo các history cùng chiều dài
    min_len = min(len(h) for h in all_histories)
    all_histories = [h[:min_len] for h in all_histories]
    mean_history = np.mean(np.vstack(all_histories), axis=0)

    avg_best = mean(best_values)
    std_best = pstdev(best_values) if len(best_values) > 1 else 0.0

    return {
        "name": algo_name,
        "avg_best": avg_best,
        "std_best": std_best,
        "mean_history": mean_history,
        "best_values": best_values,
    }


def main():
    dim = 2
    lb = np.array([-5.12, -5.12], dtype=float)
    ub = np.array([5.12, 5.12], dtype=float)

    num_particles = 20
    max_iter = 50
    num_runs = 20

    results = []

    # 0. PSO gốc
    results.append(
        run_single_algorithm(
            pso_basic,
            "PSO goc (gbest)",
            dim,
            lb,
            ub,
            num_particles,
            max_iter,
            num_runs,
            w=0.7,
            c1=1.5,
            c2=1.5,
        )
    )

    # 1. PSO w giam dan
    results.append(
        run_single_algorithm(
            pso_inertia_decreasing,
            "PSO w giam dan",
            dim,
            lb,
            ub,
            num_particles,
            max_iter,
            num_runs,
            w_max=0.9,
            w_min=0.4,
            c1=1.5,
            c2=1.5,
        )
    )

    # 2. PSO local best
    results.append(
        run_single_algorithm(
            pso_local_best,
            "PSO local best",
            dim,
            lb,
            ub,
            num_particles,
            max_iter,
            num_runs,
            w=0.7,
            c1=1.5,
            c2=1.5,
        )
    )

    # 3. PSO constriction factor
    results.append(
        run_single_algorithm(
            pso_constriction,
            "PSO constriction",
            dim,
            lb,
            ub,
            num_particles,
            max_iter,
            num_runs,
            c1=2.05,
            c2=2.05,
        )
    )

    # 4. Barebones PSO
    results.append(
        run_single_algorithm(
            barebones_pso,
            "Barebones PSO",
            dim,
            lb,
            ub,
            num_particles,
            max_iter,
            num_runs,
        )
    )

    # 5. CLPSO
    results.append(
        run_single_algorithm(
            pso_clpso,
            "CLPSO",
            dim,
            lb,
            ub,
            num_particles,
            max_iter,
            num_runs,
            w=0.7,
            c=1.5,
            pc=0.5,
        )
    )

    print("=" * 70)
    print("SO SANH PSO GOC + 5 BIEN THE TREN HAM RASTRIGIN 2D")
    print("So hat: {}, So vong lap: {}, So lan chay lap: {}".format(
        num_particles, max_iter, num_runs
    ))
    print("=" * 70)
    print("{:<20s} {:>18s} {:>18s}".format(
        "Thuat toan", "f* trung binh", "Do lech chuan"))
    print("-" * 70)

    for res in results:
        print("{:<20s} {:>18.6f} {:>18.6f}".format(
            res["name"], res["avg_best"], res["std_best"]
        ))

    print("=" * 70)

    # Có thể vẽ đồ thị hội tụ nếu matplotlib có sẵn
    try:
        import matplotlib.pyplot as plt

        plt.figure()
        for res in results:
            plt.plot(res["mean_history"], label=res["name"])
        plt.xlabel("So vong lap")
        plt.ylabel("Gia tri gbest trung binh")
        plt.legend()
        plt.title("Duong hoi tu trung binh tren ham Rastrigin 2D")
        plt.tight_layout()
        plt.show()
    except Exception as e:
        print("Khong ve duoc bieu do hoi tu (matplotlib khong san hoac loi khac).")
        print("Loi:", e)


if __name__ == "__main__":
    main()
