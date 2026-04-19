import csv
import random
from collections import defaultdict, Counter
from pathlib import Path

random.seed(42)

CATEGORIES = ["KT-XH", "VH-TT", "TT-CS", "KH-CN"]
TARGET_SPEAKERS = {"CTV-Pi_Tun", "CTV-Y_Tam", "CTV_2"}
DAT_CAU_FOLDER = "Dat_cau_all"

# speaker_id theo thư mục người nói (phần thứ 3 của path)
SPEAKER_ID_BY_FOLDER = {
    "CTV_2": "V2",
    "CTV-Pi_Tun": "PT",
    "CTV-Y_Tam": "YT",
    DAT_CAU_FOLDER: "PT",  # cùng nhãn với CTV-Pi_Tun
    # tập train
    "CTV-Dinh_Thi_Bi": "TB",
    "CTV-Y_Minh_Son": "MS",
    "CTV_1": "V1",
}


def get_category(fid):
    for c in CATEGORIES:
        if fid.startswith(c):
            return c
    return "KHÁC"


def speaker_from_path(audio_path):
    parts = (audio_path or "").replace("\\", "/").split("/")
    parts = [p for p in parts if p]
    if len(parts) >= 3:
        return parts[2]
    return "(path_lỗi)"


def speaker_id_for_row(audio_path):
    folder = speaker_from_path(audio_path)
    return SPEAKER_ID_BY_FOLDER.get(folder, folder)


def add_speaker_id(row):
    out = dict(row)
    out["speaker_id"] = speaker_id_for_row(row.get("Audio_path", ""))
    return out


def main():
    input_file = "/home/uet/cuongdam/S2T/Bahnar_data/final_dataset/original_data.csv"
    train_file = "/home/uet/cuongdam/S2T/Bahnar_data/final_dataset/train_split_unique.csv"
    test_file = "/home/uet/cuongdam/S2T/Bahnar_data/final_dataset/test_split_unique.csv"

    id_to_rows = defaultdict(list)
    fieldnames = []

    with open(input_file, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames)
        for row in reader:
            fid = row["ID"].strip()
            id_to_rows[fid].append(row)

    if "speaker_id" not in fieldnames:
        fieldnames.append("speaker_id")

    test_rows = []
    train_rows = []

    def sp(r):
        return speaker_from_path(r.get("Audio_path", ""))

    for _fid, rows in id_to_rows.items():
        target_rows = [r for r in rows if sp(r) in TARGET_SPEAKERS]
        dat_rows = [r for r in rows if sp(r) == DAT_CAU_FOLDER]
        other_rows = [r for r in rows if sp(r) not in TARGET_SPEAKERS and sp(r) != DAT_CAU_FOLDER]

        if target_rows:
            selected_row = random.choice(target_rows)
            test_rows.append(selected_row)
        elif dat_rows:
            test_rows.extend(dat_rows)
        else:
            train_rows.extend(other_rows)

    test_rows = [add_speaker_id(r) for r in test_rows]
    train_rows = [add_speaker_id(r) for r in train_rows]

    random.shuffle(train_rows)
    random.shuffle(test_rows)

    with open(test_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(test_rows)

    with open(train_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(train_rows)

    print("=== KẾT QUẢ SAU KHI XỬ LÝ ===")
    print("- Test: 3 CTV (V2/PT/YT) + toàn bộ Dat_cau_all (speaker_id=PT). Cột speaker_id đã thêm.")
    print(f"Tổng số ID độc lập: {len(id_to_rows)}")
    print(f"Số câu trong Test: {len(test_rows)}")
    print(f"Số câu trong Train: {len(train_rows)}")
    print(f"Tổng Test + Train: {len(test_rows) + len(train_rows)}")

    test_id_set = {r["ID"].strip() for r in test_rows}
    train_id_set = {r["ID"].strip() for r in train_rows}
    overlap = test_id_set.intersection(train_id_set)
    print(f"Số ID trùng giữa Train và Test (Content Leak): {len(overlap)}")

    sp_test_path = Counter(speaker_from_path(r.get("Audio_path", "")) for r in test_rows)
    sp_train_path = Counter(speaker_from_path(r.get("Audio_path", "")) for r in train_rows)
    leak_speakers = set(sp_test_path.keys()).intersection(set(sp_train_path.keys()))
    print(f"Số thư mục người nói trùng giữa Train và Test (Speaker Leak): {len(leak_speakers)}")

    sid_test = Counter(r["speaker_id"] for r in test_rows)
    print("\nPhân bố speaker_id trong tập TEST:")
    for sid, cnt in sorted(sid_test.items()):
        print(f"  {sid}: {cnt} câu")

    print("\nPhân bố thư mục (path) trong tập TEST:")
    for sp, cnt in sorted(sp_test_path.items()):
        print(f"  {sp}: {cnt} câu")

    print("\nPhân bố câu trong tập TEST (theo loại ID):")
    cat_test = Counter(get_category(r["ID"].strip()) for r in test_rows)
    for cat, cnt in sorted(cat_test.items()):
        print(f"  {cat}: {cnt} câu")

    print("\nPhân bố thư mục trong tập TRAIN:")
    for sp, cnt in sorted(sp_train_path.items()):
        print(f"  {sp}: {cnt} câu")


if __name__ == "__main__":
    main()
