import csv
import random
from collections import defaultdict
from pathlib import Path

random.seed(42)  # Cố định seed để nếu chạy lại kết quả vẫn giống nhau

def get_category(fid):
    for c in ["KT-XH", "VH-TT", "TT-CS", "KH-CN"]:
        if fid.startswith(c):
            return c
    return "KHÁC"

def main():
    input_file = "/home/uet/cuongdam/S2T/Bahnar_data/final_dataset/original_data.csv"
    train_file = "/home/uet/cuongdam/S2T/Bahnar_data/final_dataset/train_split.csv"
    test_file = "/home/uet/cuongdam/S2T/Bahnar_data/final_dataset/test_split.csv"
    
    # Gom các dòng theo ID
    id_to_rows = defaultdict(list)
    fieldnames = []
    
    with open(input_file, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        for row in reader:
            fid = row['ID'].strip()
            id_to_rows[fid].append(row)
            
    # Phân loại ID
    cat_to_ids = defaultdict(list)
    for fid in id_to_rows.keys():
        cat = get_category(fid)
        cat_to_ids[cat].append(fid)
        
    test_rows = []
    train_rows = []
    discarded_count = 0
    
    # Chọn 250 ID cho 4 loại
    for cat in ["KT-XH", "VH-TT", "TT-CS", "KH-CN"]:
        ids_in_cat = cat_to_ids[cat]
        # Trộn ngẫu nhiên
        random.shuffle(ids_in_cat)
        
        # Chọn 250 ID đầu tiên
        test_ids = ids_in_cat[:250]
        train_ids = ids_in_cat[250:]
        
        # Xử lý Test: Lấy 1 người nói ngẫu nhiên cho mỗi ID
        for fid in test_ids:
            rows_of_id = id_to_rows[fid]
            selected_row = random.choice(rows_of_id)
            test_rows.append(selected_row)
            # Số dòng bị vứt đi (các người nói khác)
            discarded_count += len(rows_of_id) - 1
            
        # Xử lý Train: Đưa tất cả các dòng của các ID còn lại vào
        for fid in train_ids:
            train_rows.extend(id_to_rows[fid])
            
    # Xử lý nhóm KHÁC: Đưa hết vào Train
    for fid in cat_to_ids["KHÁC"]:
        train_rows.extend(id_to_rows[fid])
        
    # Trộn ngẫu nhiên thứ tự các dòng trước khi lưu
    random.shuffle(train_rows)
    random.shuffle(test_rows)
    
    # Lưu file Test
    with open(test_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(test_rows)
        
    # Lưu file Train
    with open(train_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(train_rows)
        
    print(f"Tổng số ID độc lập: {len(id_to_rows)}")
    print(f"Số câu trong Test: {len(test_rows)} (250 x 4 loại)")
    print(f"Số câu trong Train: {len(train_rows)}")
    print(f"Số câu bị loại bỏ (các người nói khác của ID Test): {discarded_count}")
    print(f"Tổng kiểm tra: {len(test_rows) + len(train_rows) + discarded_count} == tổng dòng ban đầu.")

if __name__ == "__main__":
    main()
