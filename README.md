
# Demo PSO gốc + 5 biến thể trên hàm Rastrigin 2D

Gồm các file chính:

- `rastrigin.py` : định nghĩa hàm mục tiêu Rastrigin 2 chiều.
- `pso_variants.py` : cài đặt 6 thuật toán:
  - PSO gốc (gbest, w cố định)
  - PSO với hệ số quán tính giảm dần theo thời gian
  - PSO local best (lân cận vòng tròn)
  - PSO với hệ số co giãn (constriction factor)
  - Barebones PSO (không dùng vận tốc, mẫu Gaussian quanh pbest/gbest)
  - CLPSO (Comprehensive Learning PSO, mỗi chiều học từ pbest của hạt khác nhau)
- `run_pso_rastrigin_demo.py` : script chạy thử PSO gốc + 5 biến thể trên hàm
  Rastrigin, in kết quả trung bình và (nếu có matplotlib) vẽ đường hội tụ trung bình.

## Cách chạy

1. Cài Python 3 và gói `numpy`, `matplotlib` (nếu muốn vẽ hình):

```bash
pip install numpy matplotlib
```

2. Chạy script demo:

```bash
python run_pso_rastrigin_demo.py
```

3. Kết quả:

- Màn hình sẽ in bảng so sánh giá trị tốt nhất trung bình và độ lệch chuẩn
  trên nhiều lần chạy cho từng thuật toán.
- Nếu `matplotlib` khả dụng, chương trình sẽ vẽ đồ thị hội tụ trung bình
  của 6 thuật toán theo số vòng lặp.
