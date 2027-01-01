"""Pack an apartment JSONL log and its grid into an offline HTML replay."""
import argparse
import base64
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] /
                       "src/ecu/ros2_ws/src/robot_bringup"))
from apartment import Apartment

HTML = """<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Turtlebot · Объезд квартиры</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#10181f;color:#edf6fb;font:16px system-ui}
main{width:min(980px,100%);margin:auto;padding:20px}header,section,footer{display:flex;align-items:center;gap:14px;flex-wrap:wrap}
h1{font-size:clamp(22px,4vw,32px);margin:0 auto 0 0}small,p{color:#afc4ce}strong{color:#86e6c6}
canvas{display:block;width:100%;height:min(62vh,720px);background:#15242e;border-radius:20px;margin:12px 0}
input{flex:1;min-width:100px;accent-color:#83edd1}button,select{border:0;border-radius:12px;padding:10px 15px;font:inherit}
button{color:#102b27;background:#80e7c7;min-width:100px}select{color:white;background:#2c414e}
footer{justify-content:space-between;margin:16px 0}#event{min-height:44px}#time{font-variant-numeric:tabular-nums}
</style><main><header><h1>Объезд квартиры</h1><small>Turtlebot · Симуляция ROS 2</small></header>
<canvas id="scene"></canvas><section><button id="play">Смотреть</button>
<input aria-label="Положение в записи" type="range" min="0" value="0" id="slider">
<span id="time"></span><select id="rate" aria-label="Скорость воспроизведения"><option>1</option><option>4</option><option selected>10</option><option>20</option></select>×</section>
<footer><span>Путь <strong id="travel"></strong></span><span>Обзор <strong id="coverage"></strong></span><span>Касания <strong id="contacts"></strong></span></footer>
<div id="event"></div><p>Линия соединяет позиции робота с шагом около двух секунд. Стрелка показывает направление корпуса. Фон — исходная карта квартиры. Обзор показывает долю проезжих ячеек основной области, которые увидел виртуальный лидар.</p></main>
<script>
const {w,h,grid,frames}=DATA, el=id=>document.getElementById(id),
canvas=el("scene"),ctx=canvas.getContext("2d"),slider=el("slider"),btn=el("play");
const map=document.createElement("canvas");map.width=w;map.height=h;
const c=map.getContext("2d"),raw=atob(grid);
for(let i=0;i<raw.length;i++){
 const v=raw.charCodeAt(i);if(v===255)continue;
 c.fillStyle=v===0?"#314957":"#bed2dc";c.fillRect(i%w,h-1-Math.floor(i/w),1,1);
}
slider.max=frames.length-1;slider.value=slider.max;
function draw(){
 const i=+slider.value,f=frames[i],d=devicePixelRatio;
 canvas.width=canvas.clientWidth*d;canvas.height=canvas.clientHeight*d;
 const k=Math.min((canvas.width-30*d)/w,(canvas.height-30*d)/h);
 ctx.translate((canvas.width-w*k)/2,(canvas.height-h*k)/2);ctx.scale(k,k);
 ctx.imageSmoothingEnabled=false;ctx.drawImage(map,0,0);
 ctx.lineWidth=2.2*d/k;ctx.strokeStyle="#81f1ca";ctx.lineJoin="round";ctx.beginPath();
 for(let j=0;j<=i;j++)ctx.lineTo(frames[j].x,h-frames[j].y);ctx.stroke();
 ctx.fillStyle="#86e6c6";ctx.beginPath();ctx.arc(frames[0].x,h-frames[0].y,4*d/k,0,Math.PI*2);ctx.fill();
 ctx.translate(f.x,h-f.y);ctx.rotate(-f.a);ctx.scale(d/k,d/k);ctx.fillStyle="#ffcc72";ctx.lineWidth=2;
 ctx.strokeStyle="#12202c";ctx.beginPath();ctx.moveTo(12,0);ctx.lineTo(-9,-8);ctx.lineTo(-6,0);ctx.lineTo(-9,8);ctx.closePath();ctx.fill();ctx.stroke();
 el("travel").textContent=f.m.toFixed(1)+" м";el("contacts").textContent=f.c;
 el("coverage").textContent=(100*f.v).toFixed(2)+"%";el("event").textContent=f.e+(f.saved?" · Карта сохранена":"");
 el("time").textContent=Math.floor(i*2/60)+" мин "+i*2%60+" с";
}
let timer;function pause(){clearTimeout(timer);timer=null;btn.textContent="Смотреть"}
function next(){draw();if(+slider.value>=+slider.max)return pause();
timer=setTimeout(()=>{slider.value=+slider.value+1;next()},2000/+el("rate").value)}
btn.onclick=()=>{if(timer)return pause();if(slider.value===slider.max)slider.value=0;btn.textContent="Пауза";next()};
slider.oninput=()=>{pause();draw()};onresize=draw;draw();
</script></html>"""


MJ_HTML = """<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>Turtlebot · Квартира в MuJoCo</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#10181f;color:#eef6fa;font:15px system-ui;font-variant-numeric:tabular-nums}
main{width:min(1050px,100%);margin:auto;padding:clamp(12px,3vw,26px)}
header,section,.legend,label,footer{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
h1{font-size:clamp(22px,4vw,30px);margin:0 auto 0 0}
small,p,.legend,footer{color:#aac0cf;font-size:13px}p{line-height:1.55;margin-bottom:0}
.panel{background:#14232e;border:1px solid #2e4452;border-radius:16px;margin:17px 0 12px;overflow:hidden}
canvas{display:block;width:100%;height:clamp(320px,58vh,660px)}
.legend{border-top:1px solid #2e4452;padding:11px 15px;gap:9px 18px}
.legend span,label{display:inline-flex;align-items:center;gap:7px}i{display:inline-block;width:19px;border-top:3px solid #7bf0c4}
#wheel{border-top:2px dashed #ffbb61}.box{height:10px;width:10px;border:none;border-radius:2px}
input{accent-color:#7be5c2}input[type=range]{flex:1;min-width:100px;margin:0}
button,select{border:1px solid #3d5565;border-radius:10px;background:#203440;color:#e3eff7;font:inherit;padding:9px 12px}
button,label,select,input{cursor:pointer}#play{background:#80e7c7;color:#102b27;font-weight:600;min-width:100px;border-color:transparent}
footer{justify-content:space-between;margin:18px 0;border-block:1px solid #2e4452;padding:14px 0}
strong{display:block;color:#ecf6fb;font-size:clamp(18px,3vw,23px);font-weight:550;margin-top:3px}
#status{color:#85e7ce;font-weight:600;margin-right:12px}#event{line-height:1.5}
#contacts.hot,#status.hot{color:#ff8577}#time{font-size:14px}label input{margin:0}
@media(max-width:600px){#slider{order:4;flex-basis:100%}footer>span{width:45%}section{justify-content:space-between;gap:7px}#play{min-width:77px}select,button{padding:9px}#time{font-size:12px}.legend{gap:9px 12px}}
</style><main><header><h1>Объезд квартиры</h1><small>Turtlebot · MuJoCo + ROS 2</small></header>
<div class="panel"><canvas id="scene" aria-label="Карта и траектории робота"></canvas>
<div class="legend" id="legend"><span><i></i>Путь корпуса</span>
<label><input id="enc" type="checkbox" checked><i id="wheel"></i>Энкодеры</label>
<label><input id="follow" type="checkbox">Следить за роботом</label></div></div>
<section><button id="play">Смотреть</button>
<input id="slider" type="range" aria-label="Время симуляции" step="any">
<span id="time"></span><select id="rate" aria-label="Скорость воспроизведения"><option value="1">1×</option><option value="2">2×</option><option value="4" selected>4×</option><option value="10">10×</option><option value="20">20×</option></select></section>
<footer><span>Путь корпуса<strong id="travel"></strong></span><span>Обзор карты<strong id="coverage"></strong></span>
<span>Расхождение позиций<strong id="delta"></strong></span><span>Касания<strong id="contacts"></strong></span></footer>
<span id="status"></span> <span id="event"></span>
<p>Положение корпуса и колёсная одометрия показаны в координатах исходной карты.
Между отсчётами положение интерполируется. Метки касаний указывают на первый отсчёт после контакта.</p></main>
<script>
const {w,h,grid,frames,origin,resolution:r,obstacles,zones}=DATA;
const el=id=>document.getElementById(id),canvas=el("scene"),ctx=canvas.getContext("2d"),
 slider=el("slider"),btn=el("play"),first=frames[0],last=frames[frames.length-1];
const kinds={bar:["Перекладина","#ee8f5a"],leg:["Ножка","#fdce69"],wall:["Стена","#b3cede"],
 carpet:["Ковёр","#b791e6"],slippery:["Скользкий пол","#5b9dde"],mirror:["Зеркало","#59d1e4"]};
for(const kind of new Set(obstacles.map(o=>o.kind))){
 const [title,color]=kinds[kind],item=document.createElement("span"),swatch=document.createElement("i");
 swatch.className="box";swatch.style.backgroundColor=color;item.append(swatch,title);el("legend").append(item);
}
if(zones.length){
 const tag=document.createElement("span");tag.textContent="Запретная зона";
 tag.style.color="#ff9d98";el("legend").append(tag);
}
const map=document.createElement("canvas");map.width=w;map.height=h;
const c=map.getContext("2d"),raw=atob(grid);
for(let i=0;i<raw.length;i++){
 const v=raw.charCodeAt(i);if(v===255)continue;
 c.fillStyle=v===0?"#314957":"#b3cede";c.fillRect(i%w,Math.floor(i/w),1,1);
}
const modes={explore:"Исследование",depart:"Выезд с дока",recover:"Восстановление",detour:"Объезд",idle:"На месте"};
const results={complete:"Карта построена",paused:"На паузе",collision:"Столкновение",timeout:"Время истекло",
 no_continuation:"Объезд не удался",incomplete:"Неполная карта",no_progress:"Нет продвижения"};
const decimal=(v,d)=>v.toFixed(d).replace(".",",");
function fmt(t){
 const hundredths=Math.round(100*t);
 return Math.floor(hundredths/6000)+":"+decimal(hundredths%6000/100,2).padStart(5,"0");
}
slider.min=first.t;slider.max=last.t;slider.value=last.t;btn.disabled=slider.disabled=last.t===first.t;
function draw(){
 const t=+slider.value,d=devicePixelRatio,ww=canvas.clientWidth,hh=canvas.clientHeight;
 let i=0;while(i+1<frames.length&&frames[i+1].t<=t)i++;
 const a=frames[i],b=frames[i+1]||a,u=b.t>a.t?(t-a.t)/(b.t-a.t):0;
 const lerp=(x,y)=>x+(y-x)*u;
 function pose(k){
   const [x,y,angle]=a[k],[xx,yy,aa]=b[k],da=aa-angle;
   return [lerp(x,xx),lerp(y,yy),angle+u*Math.atan2(Math.sin(da),Math.cos(da))];
 }
 const [x,y,yaw]=pose("p"),[wx,wy]=pose("q"),follow=el("follow").checked;
 const scale=follow?Math.min(ww,hh)/2.8:Math.min((ww-28)/(w*r),(hh-28)/(h*r));
 const cx=follow?x:origin[0]+w*r/2,cy=follow?y:origin[1]+h*r/2;
 if(canvas.width!==Math.round(ww*d)||canvas.height!==Math.round(hh*d)){
   canvas.width=Math.round(ww*d);canvas.height=Math.round(hh*d);
 }
 ctx.setTransform(d,0,0,d,0,0);ctx.clearRect(0,0,ww,hh);ctx.save();
 ctx.translate(ww/2,hh/2);ctx.scale(scale,-scale);ctx.translate(-cx,-cy);
 ctx.imageSmoothingEnabled=false;ctx.drawImage(map,...origin,w*r,h*r);
 function circle(x,y,r,color){ctx.fillStyle=color;ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.fill()}
 for(const o of obstacles){
   ctx.save();ctx.translate(o.x,o.y);ctx.rotate(o.yaw||0);ctx.beginPath();
   if(o.kind==="leg")ctx.arc(0,0,o.width/2,0,Math.PI*2);
   else ctx.rect(-o.width/2,-o.depth/2,o.width,o.depth);
   ctx.lineWidth=1.5/scale;ctx.strokeStyle=kinds[o.kind][1];ctx.fillStyle=ctx.strokeStyle+"80";
   ctx.fill();ctx.stroke();ctx.restore();
 }
 for(const zone of zones){
   ctx.save();ctx.beginPath();
   for(const p of zone)ctx.lineTo(...p);
   ctx.closePath();ctx.setLineDash([5/scale,3/scale]);ctx.lineWidth=2/scale;
   ctx.strokeStyle="#ff9d98";ctx.fillStyle="#ff9d9830";ctx.fill();ctx.stroke();ctx.restore();
 }
 function trail(key,xx,yy,color,dash){
   ctx.save();ctx.lineJoin="round";ctx.lineWidth=(dash?2:3)/scale;ctx.strokeStyle=color;
   if(dash)ctx.setLineDash([6/scale,5/scale]);
   ctx.beginPath();for(let j=0;j<=i;j++)ctx.lineTo(...frames[j][key].slice(0,2));
   ctx.lineTo(xx,yy);ctx.stroke();ctx.restore();
 }
 trail("p",x,y,"#7bf0c4",false);
 if(el("enc").checked){trail("q",wx,wy,"#ffbb61",true);circle(wx,wy,4/scale,"#ffbb61")}
 circle(first.p[0],first.p[1],3.5/scale,"#7bf0c4");
 for(let j=0;j<=i;j++)if(frames[j].c>(frames[j-1]?.c||0)){
   const [px,py]=frames[j].p;circle(px,py,8/scale,"#ff796355");circle(px,py,4/scale,"#ff8270");
 }
 ctx.translate(x,y);ctx.rotate(yaw);
 // The reference point is the drive axle, 86 mm forward of the body centre.
 ctx.lineWidth=1.4/scale;ctx.strokeStyle="#10202a";ctx.fillStyle=a.hit?"#ff8577":"#eef7fc";
 ctx.fillRect(-.211,-.125,.25,.25);ctx.strokeRect(-.211,-.125,.25,.25);
 ctx.fillStyle="#153448";ctx.beginPath();ctx.moveTo(.022,0);ctx.lineTo(-.136,.083);
 ctx.lineTo(-.103,0);ctx.lineTo(-.136,-.083);ctx.closePath();ctx.fill();
 if(a.hit){ctx.strokeStyle="#ff8577";ctx.lineWidth=2/scale;ctx.strokeRect(-.228,-.142,.284,.284)}
 ctx.restore();
 const ruler=follow ? .5 : 1;
 ctx.fillStyle="#d8eaf3";ctx.fillRect(15,hh-15,scale*ruler,2);ctx.font="12px system-ui";
 ctx.fillText(follow?"50 см":"1 м",15,hh-21);
 el("time").textContent=fmt(t)+" / "+fmt(last.t);
 el("travel").textContent=decimal(lerp(a.m,b.m),2)+" м";
 el("delta").textContent=decimal(100*Math.hypot(x-wx,y-wy),1)+" см";
 el("coverage").textContent=decimal(100*lerp(a.v,b.v),2)+"%";
 el("contacts").textContent=a.c+(a.c?" · "+(kinds[a.kind]?.[0]||"контакт"):"");
 el("contacts").classList.toggle("hot",a.c>0);
 el("status").classList.toggle("hot",a.hit||a.result==="collision");
 el("status").textContent=results[a.result]||(a.hit?"Контакт":modes[a.mode]||a.mode);
 el("event").textContent=a.e+(a.resumed?" · Движение после касания подтверждено":"");
}
let raf=0,previous;
function pause(){cancelAnimationFrame(raf);raf=0;btn.textContent="Смотреть"}
function tick(now){
 slider.value=Math.min(last.t,+slider.value+(now-previous)/1000*+el("rate").value);
 previous=now;draw();if(+slider.value>=last.t)pause();else raf=requestAnimationFrame(tick);
}
btn.onclick=()=>{if(raf)return pause();if(+slider.value>=last.t)slider.value=first.t;
 previous=performance.now();btn.textContent="Пауза";raf=requestAnimationFrame(tick)};
slider.oninput=()=>{pause();draw()};el("enc").onchange=el("follow").onchange=onresize=draw;draw();
</script></html>"""


def samples(log):
    with log.open("rb") as stream:
        for line in stream:
            if not line.lstrip().startswith(b"{"):
                continue
            try:
                row = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                if not line.endswith(b"\n"):  # the writer is still appending this row
                    break
                raise
            if "metres" in row:
                yield row


def physical_frames(rows):
    scenario = rows[0]["scenario"]
    x, y, yaw = scenario["start"]
    c, s = math.cos(yaw), math.sin(yaw)
    frames = []
    for row in rows:
        dx, dy, da = row["wheel_pose"]
        if frames and row["elapsed"] < frames[-1]["t"]:
            raise ValueError("Non-monotonic timestamps in MuJoCo log")
        frames.append(dict(
            t=row["elapsed"], p=row["pose"],
            q=[x+c*dx-s*dy, y+s*dx+c*dy, yaw+da],
            m=row["metres"], v=row["coverage"], c=row["contacts"],
            hit=row["in_contact"], kind=row["contact_kind"], resumed=row["resumed"],
            mode=row["mode"], result=row["result"], e=row["event"],
        ))
    return frames, scenario["obstacles"]


def initial_zones(scenario):
    """Draw manual exclusions in the physical world at the initial frame."""
    x, y, yaw = scenario["start"]
    c, s = math.cos(yaw), math.sin(yaw)
    return [[[x + c*u - s*v, y + s*u + c*v] for u, v in item["points"]]
            for item in scenario.get("items", []) if item["kind"] == "zone"]


def render(path, log, dest):
    rows = list(samples(log))
    if not rows:
        raise ValueError("No simulation samples")
    scenario = rows[0].get("scenario") if "wheel_pose" in rows[0] else None
    f = Apartment(path, scenario["start"] if scenario else None).floor
    data = dict(w=f.w, h=f.h, grid=base64.b64encode(f.raw.tobytes()).decode())
    if scenario:
        frames, obstacles = physical_frames(rows)
        data.update(frames=frames, origin=f.origin.tolist(), resolution=f.r,
                    obstacles=obstacles, zones=initial_zones(scenario))
        template = MJ_HTML
    else:
        data["frames"] = []
        for row in rows:
            x, y = (row["pose"][:2] - f.origin) / f.r
            data["frames"].append(dict(x=x, y=y, a=row["pose"][2], m=row["metres"],
                                       c=row["contacts"], v=row["coverage"], e=row["event"],
                                       saved=row["saved"]))
        template = HTML
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest.write_text(template.replace("DATA", payload), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("map", "log", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    render(args.map, args.log, args.output)
