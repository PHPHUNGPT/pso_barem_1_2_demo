
import numpy as np
from typing import Callable, Tuple

Array = np.ndarray


def clamp(x: Array, lb: Array, ub: Array) -> Array:
    """
    Đưa nghiệm x về trong đoạn [lb, ub] theo từng chiều (clamping).
    """
    return np.minimum(ub, np.maximum(lb, x))


def pso_basic(
    objective: Callable[[Array], float],
    dim: int,
    lb: Array,
    ub: Array,
    num_particles: int = 30,
    max_iter: int = 100,
    w: float = 0.7,
    c1: float = 1.5,
    c2: float = 1.5,
    seed: int = None,
) -> Tuple[Array, float, Array]:
    """
    PSO gốc (gbest PSO) với w, c1, c2 cố định.
    Tối thiểu hóa objective.
    """
    rng = np.random.default_rng(seed)

    # Khởi tạo vị trí và vận tốc
    positions = rng.uniform(lb, ub, size=(num_particles, dim))
    velocities = np.zeros_like(positions)

    # Khởi tạo pbest và gbest
    fitness = np.apply_along_axis(objective, 1, positions)
    pbest_pos = positions.copy()
    pbest_fit = fitness.copy()

    gbest_idx = np.argmin(pbest_fit)
    gbest_pos = pbest_pos[gbest_idx].copy()
    gbest_fit = pbest_fit[gbest_idx]

    history = []

    for t in range(max_iter):
        for i in range(num_particles):
            r1 = rng.random(dim)
            r2 = rng.random(dim)

            velocities[i] = (
                w * velocities[i]
                + c1 * r1 * (pbest_pos[i] - positions[i])
                + c2 * r2 * (gbest_pos - positions[i])
            )
            positions[i] = positions[i] + velocities[i]
            positions[i] = clamp(positions[i], lb, ub)

        fitness = np.apply_along_axis(objective, 1, positions)

        # Cập nhật pbest
        improved = fitness < pbest_fit
        pbest_pos[improved] = positions[improved]
        pbest_fit[improved] = fitness[improved]

        # Cập nhật gbest
        best_idx = np.argmin(pbest_fit)
        if pbest_fit[best_idx] < gbest_fit:
            gbest_fit = pbest_fit[best_idx]
            gbest_pos = pbest_pos[best_idx].copy()

        history.append(gbest_fit)

    return gbest_pos, float(gbest_fit), np.array(history)


def pso_inertia_decreasing(
    objective: Callable[[Array], float],
    dim: int,
    lb: Array,
    ub: Array,
    num_particles: int = 30,
    max_iter: int = 100,
    w_max: float = 0.9,
    w_min: float = 0.4,
    c1: float = 1.5,
    c2: float = 1.5,
    seed: int = None,
) -> Tuple[Array, float, Array]:
    """
    PSO với hệ số quán tính w giảm dần tuyến tính.
    """
    rng = np.random.default_rng(seed)

    positions = rng.uniform(lb, ub, size=(num_particles, dim))
    velocities = np.zeros_like(positions)

    fitness = np.apply_along_axis(objective, 1, positions)
    pbest_pos = positions.copy()
    pbest_fit = fitness.copy()

    gbest_idx = np.argmin(pbest_fit)
    gbest_pos = pbest_pos[gbest_idx].copy()
    gbest_fit = pbest_fit[gbest_idx]

    history = []

    for t in range(max_iter):
        if max_iter > 1:
            w = w_max - (w_max - w_min) * t / (max_iter - 1)
        else:
            w = w_max

        for i in range(num_particles):
            r1 = rng.random(dim)
            r2 = rng.random(dim)

            velocities[i] = (
                w * velocities[i]
                + c1 * r1 * (pbest_pos[i] - positions[i])
                + c2 * r2 * (gbest_pos - positions[i])
            )
            positions[i] = positions[i] + velocities[i]
            positions[i] = clamp(positions[i], lb, ub)

        fitness = np.apply_along_axis(objective, 1, positions)
        improved = fitness < pbest_fit
        pbest_pos[improved] = positions[improved]
        pbest_fit[improved] = fitness[improved]

        best_idx = np.argmin(pbest_fit)
        if pbest_fit[best_idx] < gbest_fit:
            gbest_fit = pbest_fit[best_idx]
            gbest_pos = pbest_pos[best_idx].copy()

        history.append(gbest_fit)

    return gbest_pos, float(gbest_fit), np.array(history)


def pso_local_best(
    objective: Callable[[Array], float],
    dim: int,
    lb: Array,
    ub: Array,
    num_particles: int = 30,
    max_iter: int = 100,
    w: float = 0.7,
    c1: float = 1.5,
    c2: float = 1.5,
    seed: int = None,
) -> Tuple[Array, float, Array]:
    """
    PSO local-best với lân cận vòng tròn {i-1, i, i+1}.
    """
    rng = np.random.default_rng(seed)

    positions = rng.uniform(lb, ub, size=(num_particles, dim))
    velocities = np.zeros_like(positions)

    fitness = np.apply_along_axis(objective, 1, positions)
    pbest_pos = positions.copy()
    pbest_fit = fitness.copy()

    history = []

    def neighborhood_best(idx: int) -> Array:
        left = (idx - 1) % num_particles
        right = (idx + 1) % num_particles
        indices = np.array([left, idx, right], dtype=int)
        local_idx = indices[np.argmin(pbest_fit[indices])]
        return pbest_pos[local_idx]

    for t in range(max_iter):
        for i in range(num_particles):
            r1 = rng.random(dim)
            r2 = rng.random(dim)

            lbest = neighborhood_best(i)

            velocities[i] = (
                w * velocities[i]
                + c1 * r1 * (pbest_pos[i] - positions[i])
                + c2 * r2 * (lbest - positions[i])
            )
            positions[i] = positions[i] + velocities[i]
            positions[i] = clamp(positions[i], lb, ub)

        fitness = np.apply_along_axis(objective, 1, positions)
        improved = fitness < pbest_fit
        pbest_pos[improved] = positions[improved]
        pbest_fit[improved] = fitness[improved]

        best_idx = np.argmin(pbest_fit)
        gbest_fit = pbest_fit[best_idx]
        history.append(gbest_fit)

    best_idx = np.argmin(pbest_fit)
    gbest_pos = pbest_pos[best_idx].copy()
    gbest_fit = pbest_fit[best_idx]

    return gbest_pos, float(gbest_fit), np.array(history)


def pso_constriction(
    objective: Callable[[Array], float],
    dim: int,
    lb: Array,
    ub: Array,
    num_particles: int = 30,
    max_iter: int = 100,
    c1: float = 2.05,
    c2: float = 2.05,
    seed: int = None,
) -> Tuple[Array, float, Array]:
    """
    PSO với hệ số co giãn (constriction factor) theo Clerc-Kennedy.
    """
    rng = np.random.default_rng(seed)

    phi = c1 + c2
    if phi <= 4.0:
        raise ValueError("Yeu cau c1 + c2 > 4 de tinh constriction factor.")
    chi = 2.0 / abs(2.0 - phi - np.sqrt(phi**2 - 4.0 * phi))

    positions = rng.uniform(lb, ub, size=(num_particles, dim))
    velocities = np.zeros_like(positions)

    fitness = np.apply_along_axis(objective, 1, positions)
    pbest_pos = positions.copy()
    pbest_fit = fitness.copy()

    gbest_idx = np.argmin(pbest_fit)
    gbest_pos = pbest_pos[gbest_idx].copy()
    gbest_fit = pbest_fit[gbest_idx]

    history = []

    for t in range(max_iter):
        for i in range(num_particles):
            r1 = rng.random(dim)
            r2 = rng.random(dim)

            velocities[i] = chi * (
                velocities[i]
                + c1 * r1 * (pbest_pos[i] - positions[i])
                + c2 * r2 * (gbest_pos - positions[i])
            )
            positions[i] = positions[i] + velocities[i]
            positions[i] = clamp(positions[i], lb, ub)

        fitness = np.apply_along_axis(objective, 1, positions)
        improved = fitness < pbest_fit
        pbest_pos[improved] = positions[improved]
        pbest_fit[improved] = fitness[improved]

        best_idx = np.argmin(pbest_fit)
        if pbest_fit[best_idx] < gbest_fit:
            gbest_fit = pbest_fit[best_idx]
            gbest_pos = pbest_pos[best_idx].copy()

        history.append(gbest_fit)

    return gbest_pos, float(gbest_fit), np.array(history)


def barebones_pso(
    objective: Callable[[Array], float],
    dim: int,
    lb: Array,
    ub: Array,
    num_particles: int = 30,
    max_iter: int = 100,
    seed: int = None,
) -> Tuple[Array, float, Array]:
    """
    Barebones PSO (khong dung van toc).
    Vị trí mới lấy từ phân phối Gaussian quanh trung điểm giữa pbest và gbest.
    """
    rng = np.random.default_rng(seed)

    positions = rng.uniform(lb, ub, size=(num_particles, dim))

    fitness = np.apply_along_axis(objective, 1, positions)
    pbest_pos = positions.copy()
    pbest_fit = fitness.copy()

    gbest_idx = np.argmin(pbest_fit)
    gbest_pos = pbest_pos[gbest_idx].copy()
    gbest_fit = pbest_fit[gbest_idx]

    history = []

    for t in range(max_iter):
        for i in range(num_particles):
            m = 0.5 * (pbest_pos[i] + gbest_pos)
            s = np.abs(pbest_pos[i] - gbest_pos)
            # Để tránh độ lệch chuẩn = 0, cộng epsilon nhỏ
            s = s + 1e-8

            positions[i] = rng.normal(loc=m, scale=s)
            positions[i] = clamp(positions[i], lb, ub)

        fitness = np.apply_along_axis(objective, 1, positions)
        improved = fitness < pbest_fit
        pbest_pos[improved] = positions[improved]
        pbest_fit[improved] = fitness[improved]

        best_idx = np.argmin(pbest_fit)
        if pbest_fit[best_idx] < gbest_fit:
            gbest_fit = pbest_fit[best_idx]
            gbest_pos = pbest_pos[best_idx].copy()

        history.append(gbest_fit)

    return gbest_pos, float(gbest_fit), np.array(history)


def pso_clpso(
    objective: Callable[[Array], float],
    dim: int,
    lb: Array,
    ub: Array,
    num_particles: int = 30,
    max_iter: int = 100,
    w: float = 0.7,
    c: float = 1.5,
    pc: float = 0.5,
    seed: int = None,
) -> Tuple[Array, float, Array]:
    """
    Comprehensive Learning PSO (CLPSO) đơn giản.
    Mỗi chiều của hạt có thể học từ pbest của hạt khác nhau.
    """
    rng = np.random.default_rng(seed)

    positions = rng.uniform(lb, ub, size=(num_particles, dim))
    velocities = np.zeros_like(positions)

    fitness = np.apply_along_axis(objective, 1, positions)
    pbest_pos = positions.copy()
    pbest_fit = fitness.copy()

    # Mỗi hạt có vector exemplar index cho từng chiều
    exemplars = rng.integers(low=0, high=num_particles, size=(num_particles, dim))

    def refresh_exemplars_for_particle(i: int):
        """
        Cập nhật vector exemplar cho hạt i, đảm bảo có ít nhất một chiều
        học từ hạt khác (nếu có thể).
        """
        for d in range(dim):
            if rng.random() < pc:
                # chọn một hạt khác bất kỳ làm người dạy cho chiều d
                j = rng.integers(0, num_particles)
                if j == i and num_particles > 1:
                    j = (j + 1) % num_particles
                exemplars[i, d] = j
            else:
                exemplars[i, d] = i

    # Khởi tạo exemplars
    for i in range(num_particles):
        refresh_exemplars_for_particle(i)

    history = []

    for t in range(max_iter):
        for i in range(num_particles):
            # Với xác suất nhỏ, làm mới exemplar để tránh kẹt
            if rng.random() < 0.1:
                refresh_exemplars_for_particle(i)

            r = rng.random(dim)

            # Xây dựng vector "người dạy" theo từng chiều
            teacher = np.empty(dim, dtype=float)
            for d in range(dim):
                teacher_idx = exemplars[i, d]
                teacher[d] = pbest_pos[teacher_idx, d]

            velocities[i] = (
                w * velocities[i]
                + c * r * (teacher - positions[i])
            )
            positions[i] = positions[i] + velocities[i]
            positions[i] = clamp(positions[i], lb, ub)

        fitness = np.apply_along_axis(objective, 1, positions)
        improved = fitness < pbest_fit
        pbest_pos[improved] = positions[improved]
        pbest_fit[improved] = fitness[improved]

        best_idx = np.argmin(pbest_fit)
        gbest_fit = pbest_fit[best_idx]
        history.append(gbest_fit)

    best_idx = np.argmin(pbest_fit)
    gbest_pos = pbest_pos[best_idx].copy()
    gbest_fit = pbest_fit[best_idx]

    return gbest_pos, float(gbest_fit), np.array(history)
