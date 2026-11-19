
import pandas as pd
from pathlib import Path

folder = Path(__file__).resolve().parent

files = [
    '삼성전자_매도.xlsx',
    '삼성전자_매수.xlsx',
    '삼성전자_순매수.xlsx',
    '하이닉스_매도.xlsx',
    '하이닉스_매수.xlsx',
    '하이닉스_순매수.xlsx'
]

print('데이터 폴더:', folder)
print('폴더 존재 여부:', folder.exists())
print()

print('폴더 안의 엑셀 파일 목록')
for path in folder.glob('*.xlsx'):
    print(path.name)

print()

for filename in files:
    path = folder / filename

    print(f'\n===== {filename} =====')

    if not path.exists():
        print('파일을 찾을 수 없습니다.')
        continue

    try:
        df = pd.read_excel(path, header=None)

        print('데이터 크기:', df.shape)
        print('처음 12행:')
        print(df.head(12).to_string(index=False, header=False))

    except Exception as e:
        print('파일 읽기 오류:', e)

print('\n모든 파일 확인 완료!')
