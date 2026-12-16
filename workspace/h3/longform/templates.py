from pathlib import Path
import json
root=Path(__file__).resolve().parents[3]
work=root/'workspace/comfy'
stage=root/'tmp/longform/workflows'
subject='雨后清晨的静谧花园池塘，只有参考图中的一只明黄色折纸船。保持同一只船的尖角、折痕和颜色，青绿色的水面，晨光从右侧穿过树叶。写实电影质感，缓慢平稳的连续摄影。贯穿轻柔水声、微风与远处鸟鸣，无人声、音乐或字幕。'
actions=[
'低机位近景，纸船在画面中央轻轻起伏，水面倒影清晰。树叶上的水珠轻响。',
'微风吹出细小的波纹，船尖轻轻转向右侧。镜头缓慢跟随，保持整只船入画。',
'一滴水落在船左侧，清脆的一声，圆形涟漪缓缓扩散，纸船晃了晃。',
'镜头缓缓升高到斜俯视，水波绕过船身，船继续沿着亮斑向前漂。',
'云影移开，金色细碎的光点在船身后闪动。两声清楚的鸟鸣，微风渐弱。',
'镜头与船一起缓慢向前，船漂入一片安静的水面，倒影慢慢恢复，水声轻柔。',
'一片狭长的芦苇倒影从左边掠过，纸船的船尖轻轻转动。微风重新吹响叶片。',
'镜头贴近水面，纸船从绿色倒影旁滑过，水流在船尾形成细细的波纹。',
'两滴水先后落在远处，水面荡开两圈细小波纹。纸船缓缓起伏，镜头平稳跟随。',
'纸船回到晨光下，镜头慢慢后退，露出两侧虚化的水草，传来远处的鸟鸣。',
'微风逐渐停息，船安静地漂着，右侧的晨光在青绿水面上投下温暖的光带。',
'镜头停稳，整只黄色纸船和倒影安静地留在画面中间，最后一道水纹散去，轻柔的水声渐弱。']
for i,duration in [('20',30),('21',60)]:
    d=json.loads((work/'18-api.json').read_text())
    p=d['prompt'];g=d['extra_data']['extra_pnginfo']['workflow']
    nodes={n['id']:n for n in g['nodes']}
    name=f'{i} H3 {duration}秒连续有声视频'
    fn='h3-steps-40e70b0fd82a1507.png'
    assert (work/'input'/fn).exists()
    p['5']['inputs']['image']=nodes[5]['widgets_values'][0]=fn
    typ='H3LongReference'
    args=dict(duration=f'{duration} 秒',subject=subject,script='\n'.join(actions[:duration//5]),seed=121430)
    p['3']=dict(class_type=typ,inputs=dict(image=['5',0],**args))
    nodes[3].update(type=typ,title=name,properties={'Node name for S&R':typ},
        inputs=[dict(name='image',type='IMAGE',link=1)],size=[610,775 if duration==60 else 580],
        widgets_values=[*args.values(),'fixed'])
    nodes[4].update(pos=[1050,0],title='成片 · 精确时长与有声预览')
    nodes[5]['title']='共同参考图 · 可替换'
    g['extra']['ds']=dict(scale=.80,offset=[120,92])
    for dest,data in [(work/f'{i}-api.json',d),(stage/f'{name}.json',g)]:
        dest.write_text(json.dumps(data,ensure_ascii=False,indent=2))
