/* Helpers shared by every explainer. Colours are read from the page so drawings follow the light/dark switch. */
window.XP={
  root:()=>document.querySelector('.xp'),
  color:n=>getComputedStyle(document.querySelector('.xp')).getPropertyValue('--'+n).trim(),
  onTheme:f=>new MutationObserver(f).observe(document.documentElement,{attributes:true,attributeFilter:['class']}),
  onSize:(el,f)=>{const o=new ResizeObserver(f);o.observe(el);return o},
  /* sizes a canvas to its CSS box and returns its size in CSS pixels */
  fit(cv){const r=cv.getBoundingClientRect(),d=window.devicePixelRatio||1,w=Math.round(r.width*d),h=Math.round(r.height*d);
    if(cv.width!==w||cv.height!==h){cv.width=w;cv.height=h}
    const g=cv.getContext('2d');g.setTransform(d,0,0,d,0,0);return{g,W:r.width,H:r.height}},
  /* runs f(seconds) each frame, only while the element is on screen */
  loop(el,f){let on=false,last=0;const tick=t=>{if(!on)return;f(Math.min(.05,(t-last)/1000));last=t;requestAnimationFrame(tick)};
    new IntersectionObserver(e=>{const v=e[e.length-1].isIntersecting;if(v&&!on){on=true;last=performance.now();requestAnimationFrame(tick)}else if(!v)on=false},{rootMargin:'120px'}).observe(el)},
  still:matchMedia('(prefers-reduced-motion: reduce)').matches,
  font:(px,w=500)=>`${w} ${px}px "Junicode Math",JunicodeVF,Georgia,serif`
};
