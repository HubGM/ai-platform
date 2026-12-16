"""Read-only inspection of saved H3 jobs via the local CPU utility."""
from pathlib import Path
import subprocess
from comfy_api.latest import io
from .film import ROOT,output

class QualityReview(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id='H3QualityReview',display_name='H3 素材检查',category='H3 / 质检',is_output_node=True,
            inputs=[
                io.Combo.Input('kind',options=['分镜','成片'],display_name='检查类型'),
                io.String.Input('job',default='latest',display_name='编号',dynamic_prompts=False,
                                tooltip='输入分镜或成片的目录编号。latest 选取最近保存的记录。')
            ],
            outputs=[io.String.Output('检查结果')])

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float('nan')

    @classmethod
    def execute(cls,kind,job):
        mode={'分镜':'board','成片':'film'}[kind]
        cmd=[ROOT/'bin/h3-review','--path-only',mode,'--',job.strip()]
        proc=subprocess.run(cmd,timeout=300,capture_output=True,text=True,cwd=ROOT)
        if proc.returncode:
            raise ValueError('未能检查素材，请核对类型和编号。'+proc.stderr[-240:])
        page=Path(proc.stdout.strip())
        base=output()
        folder=page.parent
        if page.resolve()!=page or folder.parent!=base/'reviews' or page.name!='review.html':
            raise ValueError('请检查报告目录')
        text=(folder/'summary.txt').read_text()+'\n\n下载后用浏览器打开\n'+str(page)
        images=[dict(filename=p.name,subfolder=str(folder.relative_to(base)),type='output')
                for p in sorted(folder.glob('still-*.jpg'))]
        return io.NodeOutput(text,ui={'images':images})
