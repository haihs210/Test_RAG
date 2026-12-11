"""Coverage Intelligence Platform - bản hiện thực tham chiếu của thuật toán CF-SCD.

CF-SCD = Coverage Fingerprint - Spatial Change Detection (Dấu vân tay vùng
phủ - Phát hiện biến động không gian): đây là thuật toán cốt lõi của toàn
bộ package, dùng để phát hiện và chẩn đoán các bất thường vùng phủ sóng vô
tuyến dựa trên dữ liệu UE Report (báo cáo đo đạc từ thiết bị đầu cuối).

Package này biến đổi dữ liệu đầu vào (UE Report + thông tin kỹ thuật/lắp
đặt của cell + dữ liệu Alarm) qua 7 bước xử lý tuần tự, tương ứng với 7
module con trong package:
  1. Coverage Fingerprint (features.py): nén hàng triệu mẫu đo UE Report
     thành một "dấu vân tay vùng phủ" duy nhất cho mỗi cell, mỗi chu kỳ
     quan sát (mỗi ngày) - gồm 5 nhóm đặc trưng Signal/Distance/Ring/
     Direction/Grid.
  2. Đường chuẩn lịch sử - Baseline (baseline.py): tính trung bình/trung
     vị/MAD (Median Absolute Deviation) của fingerprint theo cửa sổ thời
     gian trượt (7-30 ngày) để biết "trạng thái bình thường" của từng cell.
  3. Phát hiện biến động không gian (detection.py): so sánh fingerprint
     hiện tại với baseline bằng 3 phương pháp độc lập (rule-based, Spatial
     Similarity Index, time-series EWMA/CUSUM), rồi bỏ phiếu đa số
     (ensemble voting) để quyết định có cảnh báo hay không.
  4. Phân tích nguyên nhân gốc - Root Cause Analysis (rca.py): đối chiếu
     mẫu hình biến động với tương quan cell lân cận, thư viện luật chuyên
     gia và dữ liệu Alarm để suy ra nguyên nhân khả dĩ nhất.
  5. Coverage Health Score (health_score.py): quy đổi toàn bộ kết quả phân
     tích thành một điểm số 0-100 duy nhất, tổng hợp được theo nhiều cấp
     quản lý (cell -> cụm -> tỉnh -> toàn mạng).

`pipeline.py` là module điều phối (orchestration), gọi lần lượt 5 module
trên theo đúng thứ tự; `config.py` chứa toàn bộ tham số có thể tinh chỉnh
của thuật toán.
"""

# Import 2 thành phần được coi là "giao diện công khai" (public API) của
# package: lớp cấu hình (tham số thuật toán) và lớp pipeline (điểm vào duy
# nhất để chạy toàn bộ 7 bước xử lý từ dữ liệu thô đến cảnh báo/điểm số).
from .config import CFSCDConfig
from .pipeline import CoverageIntelligencePipeline

# __all__ giới hạn những gì `from coverage_intelligence import *` sẽ nhập -
# chỉ 2 lớp trên là đủ để người dùng package khởi tạo và chạy pipeline,
# các module nội bộ khác (features, baseline, detection...) vẫn truy cập
# được qua `coverage_intelligence.<ten_module>` nếu cần tùy biến sâu hơn.
__all__ = ["CFSCDConfig", "CoverageIntelligencePipeline"]
