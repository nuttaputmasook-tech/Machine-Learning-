# EEG Classification Using Decision Tree

โปรเจกต์ตัวอย่างการจำแนกระดับความเครียดจากข้อมูลคุณลักษณะ EEG ด้วยอัลกอริทึม Decision Tree โดยใช้ Python และ Scikit-learn

## 1\. วัตถุประสงค์

* ศึกษากระบวนการจำแนกข้อมูล EEG ด้วย Machine Learning
* เตรียมข้อมูลและแปลงตัวแปรหมวดหมู่ให้โมเดลใช้งานได้
* ฝึก Decision Tree เพื่อจำแนกค่า `stress` เป็น 3 คลาส (0, 1, 2)
* ประเมินผลด้วย Accuracy, Precision, Recall, F1-score และ Confusion Matrix

## 2\. Dataset

ไฟล์ `dataset/eeg\\\_dataset.csv` มี 2,000 แถว และ 12 คอลัมน์ ได้แก่
`subject\\\_id`, `session\\\_id`, `age`, `gender`, `time\\\_of\\\_day`,
`eeg\\\_mean`, `eeg\\\_std`, `eeg\\\_max`, `eeg\\\_min`, `valence`, `arousal`, `stress`

จากการตรวจสอบไฟล์ที่ใช้ในการทดลอง:

* จำนวนข้อมูล: 2,000 แถว
* จำนวนคอลัมน์: 12
* Missing values: 0
* Duplicate rows: 0

**ข้อจำกัดของข้อมูล:** ไฟล์นี้เป็นข้อมูลคุณลักษณะ EEG ที่สรุปเป็นค่าสถิติแล้ว ไม่ใช่สัญญาณ EEG ดิบ จึงไม่ได้ทำ signal filtering หรือ feature extraction จาก raw waveform ในโปรเจกต์นี้

## 3\. ตัวแปรที่ใช้

* Target: `stress` (ค่าคลาส 0, 1, 2 ตามรหัสใน Dataset)
* Features: `age`, `gender`, `time\\\_of\\\_day`, `eeg\\\_mean`, `eeg\\\_std`, `eeg\\\_max`, `eeg\\\_min`
* ไม่นำ `subject\\\_id` และ `session\\\_id` มาเป็นตัวแปรทำนาย เพราะเป็นรหัสระบุตัวอย่าง/รอบการทดลอง
* ไม่นำ `valence` และ `arousal` มาใช้ในรอบทดลองนี้ เพื่อแยกเป้าหมายการจำแนก stress ให้ชัดเจน

## 4\. วิธีการทำงาน

1. อ่านข้อมูล CSV ด้วย Pandas
2. ตรวจสอบคอลัมน์ที่จำเป็นและจัดการแถวที่มีค่าว่าง
3. แปลง `gender` และ `time\\\_of\\\_day` ด้วย One-Hot Encoding
4. แบ่งข้อมูลเป็น Training 80% และ Testing 20% ด้วย `random\\\_state=42` และ `stratify=y`
5. ฝึก Decision Tree โดยใช้ Gini และกำหนด `max\\\_depth=5`
6. ทำนายข้อมูลทดสอบและคำนวณผลประเมิน
7. บันทึกกราฟ Confusion Matrix, Decision Tree และไฟล์โมเดล

## 5\. ติดตั้งและใช้งาน

ต้องมี Python 

```bash
# 1) สร้าง virtual environment 
python -m venv .venv

# Windows
.venv\\\\Scripts\\\\activate

# 2) ติดตั้ง library
pip install -r requirements.txt

# 3) รันโปรแกรม
python main.py
```

เมื่อรันเสร็จ ไฟล์ผลลัพธ์จะอยู่ในโฟลเดอร์ `results/`

## 6\. ผลการทดลอง

ใช้การแบ่งข้อมูลแบบ stratified: Training 1,600 แถว และ Testing 400 แถว
ในการทดลองรอบแรกด้วย Decision Tree ที่ `max\\\_depth=5` ได้ Accuracy ประมาณ **0.3725 (37.25%)**.

ผลรายคลาสจากชุดทดสอบ:

* Class 0: Precision 0.44, Recall 0.09, F1-score 0.14
* Class 1: Precision 0.46, Recall 0.05, F1-score 0.08
* Class 2: Precision 0.36, Recall 0.94, F1-score 0.53

โมเดลทำนาย Class 2 ได้ดีกว่า Class 0 และ 1 อย่างชัดเจน จึงยังไม่เหมาะสำหรับใช้งานจริง ผลนี้เป็นเพียงการทดลองกับไฟล์ Dataset ที่แนบมา ไม่ใช่เครื่องมือวินิจฉัยหรือประเมินสุขภาพทางการแพทย์

## 7\. ข้อเสนอแนะในการพัฒนาต่อ

* ทดลองปรับ `max\\\_depth`, `min\\\_samples\\\_split` และ `min\\\_samples\\\_leaf`
* ใช้ cross-validation เพื่อประเมินความเสถียร
* เปรียบเทียบกับ Random Forest หรือโมเดลอื่น
* ตรวจสอบที่มาของ Label และวิธีเก็บข้อมูลก่อนสรุปความหมายเชิงพฤติกรรม
* หากมีข้อมูลดิบ ค่อยเพิ่มขั้นตอนกรองสัญญาณและสกัดคุณลักษณะจาก EEG

## 8\. โครงสร้างโปรเจกต์

```text
EEG-Decision-Tree/
├── dataset/
│   └── eeg\\\_dataset.csv
├── flowchart/
│   └── flowchart.mmd
├── results/
│   ├── classification\\\_report.txt
│   ├── confusion\\\_matrix.png
│   ├── decision\\\_tree.png
│   ├── decision\\\_tree\\\_model.joblib
│   └── summary.json
├── src/
│   └── train\\\_model.py
├── main.py
├── requirements.txt
└── README.md
```

## 9\. License / Data

ตรวจสอบเงื่อนไขการใช้งานและการเผยแพร่ของแหล่ง Dataset ก่อนเผยแพร่ไฟล์ข้อมูลขึ้น Repository สาธารณะ

