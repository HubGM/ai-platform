"""Export the Dec 15 snapshot without reading model weights or rescanning videos."""
import csv
import json
from pathlib import Path

folder = Path(__file__).resolve().parents[3] / 'outputs/h3/experiments/review-20261215'
jobs = json.loads((folder / 'survey.json').read_text())
films = []
boards = []
unique_films = {}
unique_boards = {}

for job in jobs:
    name = job['source']
    if job['kind'] == 'film':
        unique_films.setdefault(job['sha256'], job)
        for r in job['rows']:
            films.append([name, job['sha256'], job['duration'], job['frames'], job['fps'],
                          job['has_audio'], ' / '.join(job['issues']), r['index'], r['start'], r['end'],
                          r['still_s'], r['flat_s'], r['delta'], r['rms_dbfs'], r['peak_dbfs'],
                          r['silent_s'], r['rail_fraction'], ' / '.join(r['flags'])])
    elif job['kind'] == 'board':
        for r in job['rows']:
            key = tuple(img['sha256'] for img in r['images'])
            unique_boards.setdefault(key, r)
            pairs = {(pair['a'],pair['b']):pair['similarity'] for pair in r['pairs']}
            boards.append([name, r['index'], r['seed'], r.get('group'), r['rank'], r['alternatives'],
                           pairs[1,2], pairs[1,3], pairs[2,3], r['closest'], ' / '.join(r['flags']), *key])

def write(name, header, rows):
    with (folder / name).open('w', encoding='utf-8-sig', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(header.split())
        for row in rows:
            assert len(row) == len(header.split())
            writer.writerow(["'" + cell if isinstance(cell, str) and cell.lstrip().startswith(('=', '+', '-', '@')) else cell for cell in row])
    print(name, len(rows))

write('films.csv', '成片编号 原片SHA256 总秒数 总帧数 帧率 有音轨 全片提示 段号 开始秒 结束秒 最长低变化秒 最长极端亮度秒 平均帧差 RMS_dBFS 峰值_dBFS 最长低电平秒 接近满幅样本占比 段落提示', films)
write('boards.csv', '分镜编号 组号 首镜种子 同提示词首组号 组内名次 同提示词组数 SSIM_12 SSIM_13 SSIM_23 最高相似度 提示 图1_SHA256 图2_SHA256 图3_SHA256', boards)
print('Unique films, boards, flagged boards:', len(unique_films), len(unique_boards),
      sum(bool(r['flags']) for r in unique_boards.values()))
print('All frames, duration:', sum(j['frames'] for j in jobs if j['kind']=='film'),
      sum(j['duration'] for j in jobs if j['kind']=='film'))
