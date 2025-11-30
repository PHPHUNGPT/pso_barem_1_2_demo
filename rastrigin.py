
import numpy as np

def rastrigin_2d(x: np.ndarray) -> float:
    """
    Hàm Rastrigin 2D chuẩn cho bài toán tối ưu.
    x: mảng numpy 1D có độ dài 2, x[0] = X, x[1] = Y.
    Trả về giá trị f(x, y).
    """
    X, Y = x[0], x[1]
    return (
        X**2
        + Y**2
        - 10.0 * np.cos(2.0 * np.pi * X)
        - 10.0 * np.cos(2.0 * np.pi * Y)
        + 20.0
    )
