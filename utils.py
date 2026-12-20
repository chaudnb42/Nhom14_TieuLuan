import json
import time
import pandas as pd
import requests
from sklearn.linear_model import LinearRegression
import os
DATA_RAW = "data/raw/"
DATA_PROCESSED = "data/processed/"


def lay_wikimedia_pageviews(
    ds_bai_viet=None,
    start_ymd="20221231",
    end_ymd="20240131",
    tep_du_phong="",
):
    """Người viết: Đàm Ngọc Bảo Châu. Gọi Wikimedia Pageviews API trước; nếu API lỗi/không có dữ liệu
    mới đọc tệp dự phòng trong data/raw/."""

    headers = {
        "User-Agent": "MarketingCampaignStudentProject/1.0 (contact: chaudam.31251021543@st.ueh.edu.vn)"
    }

    raw_items = []
    rows = []
    co_loi_api = False

    for ten_kenh, ten_bai in ds_bai_viet:
        url = (
            "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
            f"en.wikipedia.org/all-access/user/{ten_bai}/daily/{start_ymd}/{end_ymd}"
        )
        da_lay_duoc = False
        for lan in range(3):
            try:
                resp = requests.get(url, headers=headers, timeout=20)
                resp.raise_for_status()
                items = resp.json().get("items", [])
                raw_items.append({
                    "channel_wiki": ten_kenh,
                    "article": ten_bai,
                    "url": url,
                    "items_count": len(items),
                    "items": items,
                })
                for it in items:
                    ts = str(it.get("timestamp", ""))
                    if len(ts) >= 8:
                        rows.append({
                            "date": f"{ts[0:4]}-{ts[4:6]}-{ts[6:8]}",
                            "channel_wiki": ten_kenh,
                            "article": str(it.get("article", ten_bai)),
                            "wiki_views": int(it.get("views", 0)),
                        })
                print(f"Lấy thành công trang {ten_kenh}: {len(items)} ngày")
                da_lay_duoc = True
                time.sleep(0.8)
                break
            except Exception as e:
                print(f"Lỗi gọi Wikimedia API cho '{ten_bai}' lần {lan + 1}:", type(e).__name__)
                time.sleep(1.5)

        if not da_lay_duoc:
            co_loi_api = True

    if rows:
        df_pv = (
            pd.DataFrame(rows)
            .drop_duplicates(subset=["date", "channel_wiki"])
            .reset_index(drop=True)
        )
        print("Tổng số dòng Wikimedia Pageviews thu thập được từ API:", len(df_pv))
        du_lieu_json = {
            "source": "wikimedia_pageviews_api",
            "project": "en.wikipedia.org",
            "granularity": "daily",
            "start_ymd": start_ymd,
            "end_ymd": end_ymd,
            "articles": raw_items,
        }
        return du_lieu_json, df_pv

    if tep_du_phong:
        try:
            df_pv = pd.read_csv(tep_du_phong)
            if not df_pv.empty:
                print("Đọc dữ liệu dự phòng từ:", tep_du_phong)
                return {"source": "saved_csv_fallback", "records": df_pv.to_dict(orient="records")}, df_pv
        except Exception as e:
            print("Không đọc được tệp dự phòng:", type(e).__name__)

    return du_lieu_json, df_pv


def luu_ban_tho_wikimedia(
    df_campaign,
    du_lieu_json,
    df_pv,
    thu_muc_raw="data/raw/",
    ngay="2026-12-16",
):
    """Người viết: Đàm Ngọc Bảo Châu. Lưu bản thô Nguồn 1 (CSV) và Nguồn 2 Wikimedia Pageviews (CSV + JSON) vào data/raw/."""

    tep_camp = thu_muc_raw + f"nguon1_campaign_raw_{ngay}.csv"
    tep_pv_csv = thu_muc_raw + f"nguon2_wikimedia_pageviews_raw_{ngay}.csv"
    tep_pv_json = thu_muc_raw + f"nguon2_wikimedia_pageviews_raw_{ngay}.json"

    try:
        df_campaign.to_csv(tep_camp, index=False, encoding="utf-8-sig")
        df_pv.to_csv(tep_pv_csv, index=False, encoding="utf-8-sig")
        with open(tep_pv_json, "w", encoding="utf-8") as f:
            json.dump(du_lieu_json, f, ensure_ascii=False, indent=2)
        print("Đã lưu bản thô Nguồn 1 & Nguồn 2 vào:", thu_muc_raw)
    except Exception as e:
        print("Lỗi khi lưu bản thô:", type(e).__name__, "-", e)

    return tep_camp, tep_pv_csv, tep_pv_json

def kiem_tra_du_lieu(df):
    'Người viết: Nguyễn Hoàng Bình An. Kiểm tra tổng quan chất lượng dữ liệu'

    # Tổng hợp thông tin của từng biến
    bang_kiem_tra = pd.DataFrame({
        "Kieu_du_lieu": df.dtypes,
        "So_luong_thieu": df.isna().sum(),
        "Ty_le_thieu (%)": (df.isna().mean() * 100).round(2),
        "So_gia_tri_duy_nhat": df.nunique()
    })

    # Kiểm tra tổng quan dữ liệu
    print("Số dòng:", df.shape[0])
    print("Số cột:", df.shape[1])
    print("Số dòng trùng lặp:", df.duplicated().sum())
    print("Tổng số giá trị thiếu:", df.isna().sum().sum())

    return bang_kiem_tra


def luu_du_lieu(df, ten_file, thu_muc=DATA_PROCESSED):
    'Người viết: Nguyễn Hoàng Bình An.Lưu và kiểm tra dữ liệu sau xử lý vào thư mục processed'
    duong_dan = os.path.join(thu_muc, ten_file)
    df.to_csv(
        duong_dan,
        index=False,
        encoding="utf-8-sig",
        date_format="%Y-%m-%d"
    )
    print("Đã lưu dữ liệu thành công.")
    print("Đường dẫn:", os.path.abspath(duong_dan))
    print("Số dòng:", df.shape[0])
    print("Số cột:", df.shape[1])
    return duong_dan


# Các hàm hỗ trợ bài toán học máy - Nhóm 14
# Người phụ trách: Lê Hồng Yến Ngân

import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


def danh_gia_phan_lop(y_true, y_pred, y_prob):
    """
    Người viết: Lê Hồng Yến Ngân

    Mục đích:
        Tính các chỉ số đánh giá hiệu suất
        của mô hình phân lớp nhị phân.

    Tham số:
        y_true: Nhãn thực tế.
        y_pred: Nhãn dự đoán.
        y_prob: Xác suất dự đoán thuộc lớp 1.

    Kết quả:
        Dictionary chứa Accuracy, Precision,
        Recall, F1-score và ROC-AUC.
    """

    ket_qua = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "F1-score": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_true, y_prob)
    }

    return ket_qua


def lap_chan_dung_cum(data, labels, features):
    """
    Người viết: Lê Hồng Yến Ngân

    Mục đích:
        Tổng hợp số lượng, tỷ trọng và giá trị
        trung bình của các biến theo từng cụm.

    Tham số:
        data: DataFrame chứa dữ liệu chiến dịch.
        labels: Nhãn cụm của các chiến dịch.
        features: Danh sách các biến cần tổng hợp.

    Kết quả:
        DataFrame mô tả chân dung từng cụm.
    """

    df_temp = data.copy()

    df_temp["cluster"] = labels

    so_luong = (
        df_temp.groupby("cluster")
        .size()
        .rename("So_luong")
    )

    ty_trong = (
        so_luong / len(df_temp) * 100
    ).rename("Ty_trong_pct")

    trung_binh = (
        df_temp.groupby("cluster")[features]
        .mean()
    )

    ket_qua = pd.concat(
        [so_luong, ty_trong, trung_binh],
        axis=1
    )

    return ket_qua