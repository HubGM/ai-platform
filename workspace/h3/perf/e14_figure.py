"""Render E14 paired hot requests from the sanitized CSV using only the standard library."""
import argparse
import csv
from html import escape
import math
from pathlib import Path
from statistics import mean


def render(data):
    colors = {'TP + SP':'#5fe1bb', 'TP only':'#edbb66', 'Fallback':'#baacf7'}
    white, muted, rule = '#eef5ff', '#b0c4df', '#344861'
    def route(r):
        tp = int(r['chunks'])>1
        if r['sp_transport']=='ce' and tp:
            return 'TP + SP'
        if r['sp_transport']=='native':
            return 'TP only' if tp else 'Fallback'
        raise ValueError('unknown strategy')
    def values(r):
        return float(r['api_s_base']),float(r['api_s_test'])
    batches = []
    for key,title in [('standard','Calibration prompts'),('heldout','Held-out prompts')]:
        part = [r for r in data if r['warmup']=='False' and r['case']==key]
        if key=='heldout':
            part.sort(key=lambda r:(int(r['tokens_per_rank']),int(r['sp_valid']),r['name']))
        batches.append((title,part))
    if [len(rs) for _,rs in batches]!=[12,13]:
        raise ValueError('need both completed cohorts')
    times = [v for _,rs in batches for r in rs for v in values(r)]
    lo,hi = math.floor(min(times)-.1),math.ceil(max(times)+.1)
    def x(t):
        return round(350+514*(t-lo)/(hi-lo),1)
    content = []
    def label(left,y,s,color=muted,size=15,align='start',bold=False):
        content.append(f'<text x="{left}" y="{y}" text-anchor="{align}" fill="{color}" '
                       f'font-size="{size}" font-weight="{600 if bold else 400}">{escape(s)}</text>')
    def line(x1,y1,x2,y2,color=rule,width=1):
        content.append(f'<path stroke="{color}" stroke-width="{width}" d="M{x1} {y1}L{x2} {y2}"/>')
    label(28,40,'H3   /   Paired API latency',white,25,bold=True)
    label(1090,39,'4 GPUs   ·   FL2VA BF16   ·   1344 × 768   ·   124 frames',align='end')
    label(28,76,'Lower latency is faster.   Positive savings favor E13.',size=16)
    for left,(text,color) in zip((535,675,821,960),[('Stock',white),*colors.items()]):
        content.append(f'<circle cx="{left}" cy="70" r="5" fill="{color}"/>')
        label(left+12,76,text,color,16)
    y = 92
    for title,rs in batches:
        a,b = zip(*(values(r) for r in rs))
        label(28,y+32,f'{title}   /   {len(rs)} pairs',white,19,bold=True)
        label(1090,y+32,f'{mean(a):.2f} s   →   {mean(b):.2f} s     ·     {100*(1-sum(b)/sum(a)):+.2f}% saved',
              white,18,'end',True)
        y += 64
        for left,s in [(28,'Order'),(102,'Shot'),(231,'Valid rows')]:
            label(left,y,s)
        label(920,y,'E13 route')
        label(1090,y,'Saved',align='end')
        step = max(1,math.ceil((hi-lo)/8))
        for t in range(lo,hi+1,step):
            label(x(t),y,f'{t} s',align='middle')
            line(x(t),y+10,x(t),y+26*len(rs)+15)
        for r in rs:
            y += 26
            a,b = values(r)
            color = colors[route(r)]
            label(28,y+4,'A → B' if r['order']=='forward' else 'B → A')
            label(102,y+4,r['name'],white)
            label(231,y+4,format(int(r['sp_valid']),','))
            line(x(a),y-1,x(b),y-1,color,2)
            content.append(f'<circle cx="{x(a)}" cy="{y-1}" r="5.5" fill="{white}"/>')
            content.append(f'<circle cx="{x(b)}" cy="{y-1}" r="4" fill="{color}"/>')
            label(920,y+4,route(r),color)
            label(1090,y+4,f'{a-b:+.2f} s',white if a>=b else '#ffaaa4',align='end')
        y += 20
        line(28,y,1090,y)
    label(28,y+31,'A = stock vLLM-Omni      B = E13 service      •      Warmups excluded. Each row uses the same first frame, prompt and seed in A and B.')
    height = y+53
    return '\n'.join([f'<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="{height}" '
                      f'viewBox="0 0 1120 {height}" role="img" aria-labelledby="title desc">',
                      '<title id="title">MiniMax H3 · E14.1 paired request times</title>',
                      '<desc id="desc">Paired stock and optimized timings by cohort and actual route. '
                      'All prompts, including fallback cases, are counted.</desc>',
                      f'<rect width="1120" height="{height}" rx="14" fill="#101c30"/>',
                      '<g font-family="Inter, DejaVu Sans, Arial, sans-serif" style="font-variant-numeric:tabular-nums">',
                      *content,'</g>','</svg>'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pairs',type=Path)
    args=parser.parse_args()
    with args.pairs.open(newline='',encoding='utf-8') as stream:
        print(render(list(csv.DictReader(stream))))
