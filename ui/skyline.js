// A travel-poster skyline, drawn in layers so the waterfront moves closest to the viewer.
(() => {
  const canvas = document.querySelector("#sky"), ctx = canvas.getContext("2d");
  const button = document.querySelector("#motion"), media = matchMedia("(prefers-reduced-motion: reduce)");
  let paused = media.matches, width, height, sky, layers, water, frame, time = 0, prev = 0;
  let target = 0, position = 0, velocity = 0;
  const palettes = {
    light: ["#e79b8c","#f6cf9e","#ffe4a9","#c28c8c","#a56f7a","#795769","#493e56","#383749","#e1a88c"],
    dark: ["#272744","#aa7382","#ffc89f","#6a587c","#5b496a","#483d5b","#302e46","#222638","#ae8091"]
  };
  function layer(draw) {
    const sheet = document.createElement("canvas");
    const scale = Math.min(devicePixelRatio || 1, 2);
    sheet.width = Math.ceil((width+64)*scale); sheet.height = Math.ceil(height*scale);
    const g = sheet.getContext("2d"); g.scale(scale,scale); draw(g); return sheet;
  }
  function rand(seed) { return () => {seed = (1664525*seed+1013904223)>>>0; return seed/4294967296;}; }
  function polygon(g, pts, color) {
    g.fillStyle=color; g.beginPath(); pts.forEach(([x,y],i)=>i?g.lineTo(x,y):g.moveTo(x,y)); g.closePath(); g.fill();
  }
  function build() {
    const bounds=canvas.getBoundingClientRect(); width=bounds.width; height=bounds.height;
    const d=Math.min(devicePixelRatio || 1,2);canvas.width=Math.round(width*d);canvas.height=Math.round(height*d);ctx.setTransform(d,0,0,d,0,0);
    const p=palettes[document.documentElement.dataset.theme], base=height*.89, span=width+64;
    const focus=width<680?.79:.76;
    sky=layer(g=>{
      const grad=g.createLinearGradient(0,0,0,height);grad.addColorStop(0,p[0]);grad.addColorStop(1,p[1]);g.fillStyle=grad;g.fillRect(0,0,span,height);
      const x=width*focus+32,y=height*.35,r=height*.27;
      for(const [k,alpha] of [[1.32,.09],[1.12,.15],[1,.93]]){g.globalAlpha=alpha;g.fillStyle=p[2];g.beginPath();g.arc(x,y,r*k,0,Math.PI*2);g.fill();}
      g.globalAlpha=.27;const random=rand(907);
      for(let i=0;i<32;i++){const x=random()*span,y=random()*height*.66;g.fillStyle=p[2];g.fillRect(x,y,10+random()*67,1);}
      g.globalAlpha=.55;g.strokeStyle=p[6];g.lineWidth=1.2;
      for(let i=0;i<6;i++){const x=width*.56+i*9,y=height*.20+Math.sin(i)*5;g.beginPath();g.moveTo(x-3,y-1);g.quadraticCurveTo(x-1,y-1,x,y+1);g.quadraticCurveTo(x+2,y-2,x+4,y-2);g.stroke();}
    });
    layers=[0,1,2].map(depth=>layer(g=>{
      const random=rand(109+depth*207), scale=height/315;
      let x=-16;
      function tower(l,b,w,h,style,landmark=false) {
        const y=b-h;const body=p[3+depth+(landmark?1:0)];
        g.fillStyle=body;
        if(style===0){g.fillRect(l,y+7,w,h-7);g.fillRect(l+4,y,w-8,10);}
        if(style===1){polygon(g,[[l,b],[l+w*.14,y],[l+w*.86,y],[l+w,b]],body);
          g.fillRect(l+w*.2,y-h*.13,1.5,h*.14);g.fillRect(l+w*.8,y-h*.13,1.5,h*.14);}
        if(style===2){g.fillRect(l,y+h*.3,w,h*.7);g.fillRect(l+w*.15,y+h*.12,w*.72,h*.3);g.fillRect(l+w*.3,y,w*.43,h*.21);g.fillRect(l+w*.48,y-h*.1,1,h*.11);}
        if(style===3){polygon(g,[[l,b],[l,y+w*.18],[l+w*.66,y],[l+w,y+w*.15],[l+w,b]],body);}
        g.save();g.globalAlpha=depth===0?.15:.35;g.fillStyle=p[2];
        const step=landmark?6:5;
        for(let j=0;j<Math.floor(w/step)-1;j++){for(let row=0;row<Math.floor(h/7)-3;row++){
          if(random()<.38)g.fillRect(l+w*.18+j*step*.8,b-6-row*6,1.8,2.3);
        }}
        g.restore();
        if(landmark && style===1){g.strokeStyle=p[4];g.lineWidth=1.3;
          for(let s=0;s<4;s++){const yy=b-(s+1)*h/4;g.beginPath();g.moveTo(l+w*.18,yy);g.lineTo(l+w*.82,yy+h/4);g.moveTo(l+w*.82,yy);g.lineTo(l+w*.18,yy+h/4);g.stroke();}}
      }
      while(x<span){const w=(11+random()*24)*(depth===2?1.2:1)*scale;
        const h=(depth===0?28+random()*58:depth===1?25+random()*48:9+random()*27)*scale;
        tower(x,base-depth*1.5,w,h,Math.floor(random()*4));x+=w+random()*4;}
      if(depth===1){
        const center=width*focus+32, s=Math.min(width/850,1)*scale;
        const silhouettes=[[-244,26,98,3],[-204,30,131,2],[-157,22,90,0],[-130,38,154,1],[-75,26,92,3],[-43,32,119,0],[0,45,182,2],[55,28,105,3],[102,37,144,2],[150,29,90,0],[191,33,102,1]];
        silhouettes.forEach(([dx,w,h,t])=>tower(center+dx*s,base,w*s,h*s,t,true));
      }
    }));
    water=layer(g=>{
      const random=rand(554);g.fillStyle=p[7];g.fillRect(0,base,span,height-base);
      g.fillStyle=p[8];g.globalAlpha=.7;g.fillRect(0,base+1,span,1);
      for(let i=0;i<260;i++){g.globalAlpha=random()*.32;g.fillRect(random()*span,base+3+random()*(height-base),2+random()*27,1);}
      g.globalAlpha=1;
    });
    render();
  }
  function paint(sheet,dx=0,dy=0){ctx.drawImage(sheet,-32+dx,dy,width+64,height);}
  function render(){if(!sky)return;paint(sky);layers.forEach((s,i)=>paint(s,position*(i+1)*4,paused?0:Math.sin(time*.00075+i)*.7*(i+1)));paint(water,position*11);}
  function tick(t){time+=prev?Math.min(t-prev,50):0;prev=t;velocity+=(target-position)*.042;velocity*=.86;position+=velocity;render();frame=requestAnimationFrame(tick);}
  function sync(){cancelAnimationFrame(frame);prev=0;button.textContent=paused?"▷":"Ⅱ";button.title=paused?"Play skyline motion":"Pause skyline motion";button.setAttribute("aria-label",button.title);
    if(paused){position=0;velocity=0;render();}else if(!document.hidden){frame=requestAnimationFrame(tick);}}
  button.onclick=()=>{paused=!paused;sync();};
  media.addEventListener("change",()=>{paused=media.matches;sync();});document.addEventListener("visibilitychange",sync);
  canvas.parentElement.addEventListener("pointermove",e=>{target=2*e.clientX/width-1;});canvas.parentElement.addEventListener("pointerleave",()=>{target=0;});
  new ResizeObserver(build).observe(canvas);new MutationObserver(build).observe(document.documentElement,{attributes:true,attributeFilter:["data-theme"]});
  build();sync();
})();
