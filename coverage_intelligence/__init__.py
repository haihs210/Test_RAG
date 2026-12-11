"""Coverage Intelligence Platform - ban hien thuc tham chieu cua thuat toan CF-SCD.

CF-SCD = Coverage Fingerprint - Spatial Change Detection (Dau van tay vung
phu - Phat hien bien dong khong gian): day la thuat toan cot loi cua toan
bo package, dung de phat hien va chan doan cac bat thuong vung phu song vo
tuyen dua tren du lieu UE Report (bao cao do dac tu thiet bi dau cuoi).

Package nay bien doi du lieu dau vao (UE Report + thong tin ky thuat/lap
dat cua cell + du lieu Alarm) qua 7 buoc xu ly tuan tu, tuong ung voi 7
module con trong package:
  1. Coverage Fingerprint (features.py): nen hang trieu mau do UE Report
     thanh mot "dau van tay vung phu" duy nhat cho moi cell, moi chu ky
     quan sat (moi ngay) - gom 5 nhom dac trung Signal/Distance/Ring/
     Direction/Grid.
  2. Duong chuan lich su - Baseline (baseline.py): tinh trung binh/trung
     vi/MAD (Median Absolute Deviation) cua fingerprint theo cua so thoi
     gian truot (7-30 ngay) de biet "trang thai binh thuong" cua tung cell.
  3. Phat hien bien dong khong gian (detection.py): so sanh fingerprint
     hien tai voi baseline bang 3 phuong phap doc lap (rule-based, Spatial
     Similarity Index, time-series EWMA/CUSUM), roi bo phieu da so
     (ensemble voting) de quyet dinh co canh bao hay khong.
  4. Phan tich nguyen nhan goc - Root Cause Analysis (rca.py): doi chieu
     mau hinh bien dong voi tuong quan cell lan can, thu vien luat chuyen
     gia va du lieu Alarm de suy ra nguyen nhan kha di nhat.
  5. Coverage Health Score (health_score.py): quy doi toan bo ket qua phan
     tich thanh mot diem so 0-100 duy nhat, tong hop duoc theo nhieu cap
     quan ly (cell -> cum -> tinh -> toan mang).

`pipeline.py` la module dieu phoi (orchestration), goi lan luot 5 module
tren theo dung thu tu; `config.py` chua toan bo tham so co the tinh chinh
cua thuat toan.
"""

# Import 2 thanh phan duoc coi la "giao dien cong khai" (public API) cua
# package: lop cau hinh (tham so thuat toan) va lop pipeline (diem vao duy
# nhat de chay toan bo 7 buoc xu ly tu du lieu tho den canh bao/diem so).
from .config import CFSCDConfig
from .pipeline import CoverageIntelligencePipeline

# __all__ gioi han nhung gi `from coverage_intelligence import *` se nhap -
# chi 2 lop tren la du de nguoi dung package khoi tao va chay pipeline,
# cac module noi bo khac (features, baseline, detection...) van truy cap
# duoc qua `coverage_intelligence.<ten_module>` neu can tuy bien sau hon.
__all__ = ["CFSCDConfig", "CoverageIntelligencePipeline"]
