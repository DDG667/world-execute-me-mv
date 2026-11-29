import * as THREE from 'three';
import type { PostQuality } from './types';

const vertex = `varying vec2 vUv; void main(){vUv=uv;gl_Position=vec4(position.xy,0.,1.);}`;
const transitionFragment = `
uniform sampler2D tCurrent,tPrevious; uniform float uMix,uGlitch,uTime,uMode; varying vec2 vUv;
float hash(vec2 p){return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453);}
float sms(float x){x=clamp(x,0.,1.);return x*x*(3.-2.*x);}
vec3 tapClamped(sampler2D t,vec2 uv){return texture2D(t,clamp(uv,vec2(.001),vec2(.999))).rgb;}
void main(){
 if(uMix>=.9999){gl_FragColor=texture2D(tCurrent,vUv);return;}
 vec2 uv=vUv;
 if(uGlitch>0.01){float row=floor(uv.y*90.);float h=hash(vec2(row,floor(uTime*24.)));uv.x+= (h-.5)*uGlitch*.12*step(.68,hash(vec2(row,17.)));}
 if(uMode>4.5&&uMode<5.5){
   // S06→S07 singularity: the proof board collapses to the point it has
   // been arguing for, then the XOR/identity stage iris-opens out of it.
   float p=sms(uMix);
   float d=length(vUv-.5);
   if(p<.5){
     float collapse=sms(p*2.);
     float scale=mix(1.,.04,collapse);
     vec2 suv=(vUv-.5)/max(.001,scale)+.5;
     float inside=smoothstep(0.,.02,suv.x)*(1.-smoothstep(.98,1.,suv.x))
                 *smoothstep(0.,.02,suv.y)*(1.-smoothstep(.98,1.,suv.y));
     vec3 col=texture2D(tPrevious,suv).rgb*inside;
     float point=exp(-d*90.)*(1.-smoothstep(0.,.2,abs(p-.5)));
     col+=vec3(.95,.78,.35)*point*.38;
     gl_FragColor=vec4(col,1.);
   }else{
     float radius=smoothstep(.5,1.,p)*.9;
     float iris=1.-smoothstep(radius-.03,radius+.03,d);
     vec3 col=texture2D(tCurrent,vUv).rgb*iris;
     float point=exp(-d*90.)*(1.-smoothstep(0.,.12,p-.5));
     float ringD=(d-radius)/.008;
     float ring=exp(-ringD*ringD)*(1.-smoothstep(.9,1.,p));
     float angle=atan(vUv.y-.5,vUv.x-.5);
     float seg=step(.42,fract(angle/6.28318*24.+p*1.5));
     col+=vec3(.95,.78,.35)*point*.34;
     col+=vec3(.47,.85,.91)*ring*(.12+.2*seg);
     gl_FragColor=vec4(col,1.);
   }
   return;
 }
 float m=sms(uMix);
 float edge=0.;
 float band=floor(vUv.y*36.);
 if(uMode>5.5&&uMode<6.5){
   // Fracture reveal: deterministic angular cells open outward from the
   // centre. Used for the isolation→fragments hand-off.
   float angle=atan(vUv.y-.5,vUv.x-.5);
   float cell=floor((angle/6.28318+.5)*28.);
   float delay=hash(vec2(cell,7.3))*.22;
   float r=length(vUv-.5)*1.3;
   float reveal=sms(uMix)*1.45-delay;
   m=1.-smoothstep(reveal-.025,reveal+.025,r);
   edge=exp(-pow((r-reveal)/.02,2.))*(1.-sms(uMix));
 }else if(uMode>6.5){
   // Push-in: the outgoing frame recedes while the incoming frame settles
   // from an over-scaled crop. Soft radial smear hides the reprojection.
   float p=sms(uMix);
   float zb=mix(1.15,1.,p);
   float za=mix(1.,.9,p);
   vec2 ub=(vUv-.5)/zb+.5;
   vec2 ua=(vUv-.5)/za+.5;
   vec3 bb=tapClamped(tCurrent,ub);
   vec3 aa=tapClamped(tPrevious,ua);
   vec2 dir=normalize(vUv-.5+vec2(.0001))*.014*(1.-p);
   aa=mix(aa,tapClamped(tPrevious,ua+dir),.35);
   bb=mix(bb,tapClamped(tCurrent,ub-dir*.5),.22*p);
   vec3 col=mix(aa,bb,p);
   gl_FragColor=vec4(col,1.);
   return;
 }else if(uMode>.5&&uMode<1.5){
   float r=length(vUv-.5)*1.35;
   m=1.-smoothstep(uMix-.07,uMix+.07,r);
   edge=exp(-pow((r-(uMix*1.35-.02))/.022,2.))*(1.-sms(uMix));
 }else if(uMode>1.5&&uMode<2.5){
   float d=vUv.x*.72+vUv.y*.28;
   m=smoothstep(uMix-.06,uMix+.06,d);
   edge=exp(-pow((d-uMix)/.02,2.))*(1.-sms(uMix));
 }else if(uMode>2.5&&uMode<3.5){
   float delay=fract(band*.618)*.22;
   m=smoothstep(clamp(uMix-delay,0.,1.)-.04,clamp(uMix-delay,0.,1.)+.04,vUv.x);
   edge=exp(-pow((vUv.x-clamp(uMix-delay,0.,1.))/.018,2.))*(1.-sms(uMix));
 }else if(uMode>3.5){
   float blind=fract(vUv.y*36.);
   m=smoothstep(uMix-.03,uMix+.03,blind+.18*fract(band*.37));
 }
 if(uGlitch>0.01){float cut=step(.5,fract(vUv.y*9.+uTime*3.));m=mix(m,step(uMix,hash(vec2(floor(vUv.y*90.),2.))),uGlitch*.65*cut);}
 vec4 a=texture2D(tPrevious,vUv);
 vec4 b=texture2D(tCurrent,uv);
 vec3 col=mix(a.rgb,b.rgb,m);
 col+=edge*vec3(.92,.78,.5)*.2;
 gl_FragColor=vec4(col,1.);
}`;
const brightFragment = `uniform sampler2D tInput;uniform float uThreshold;varying vec2 vUv;
void main(){vec3 c=texture2D(tInput,vUv).rgb;float l=dot(c,vec3(.2126,.7152,.0722));gl_FragColor=vec4(c*smoothstep(uThreshold,uThreshold+.42,l),1.);}`;
const blurFragment = `uniform sampler2D tInput;uniform vec2 uDirection;varying vec2 vUv;void main(){vec3 c=texture2D(tInput,vUv).rgb*.227027;c+=texture2D(tInput,vUv+uDirection*1.384615).rgb*.316216;c+=texture2D(tInput,vUv-uDirection*1.384615).rgb*.316216;c+=texture2D(tInput,vUv+uDirection*3.230769).rgb*.070270;c+=texture2D(tInput,vUv-uDirection*3.230769).rgb*.070270;gl_FragColor=vec4(c,1.);}`;
const finalFragment = `
uniform sampler2D tScene,tBloom0,tBloom1,tBloom2,tBloom3;
uniform float uTime,uGrain,uVignette,uScanline,uAberration,uExposure,uLens,uSharpen,uStreak,uBloomStrength,uHalation,uSaturation,uContrast,uLift,uGain,uFlash,uDither,uRoll,uZoom,uWarpX,uWarpY;
uniform vec2 uResolution;uniform vec3 uTint;varying vec2 vUv;
float hash(vec2 p){return fract(sin(dot(p,vec2(12.9898,78.233)))*43758.5453);}
vec3 aces(vec3 x){return clamp((x*(2.51*x+.03))/(x*(2.43*x+.59)+.14),0.,1.);}
mat2 rot(float a){float c=cos(a),s=sin(a);return mat2(c,-s,s,c);}
vec2 warp(vec2 uv){vec2 p=uv-.5;p=rot(uRoll)*p;p/=uZoom;p+=vec2(uWarpX,uWarpY);return clamp(p+.5,vec2(.001),vec2(.999));}
void main(){
 vec2 uv=warp(vUv);
 vec2 d=uv-.5;vec2 lensUv=uv+d*dot(d,d)*uLens;
 vec3 center=texture2D(tScene,lensUv).rgb;
 vec2 px=1./uResolution;
 vec3 n=texture2D(tScene,lensUv+vec2(px.x,0.)).rgb+texture2D(tScene,lensUv-vec2(px.x,0.)).rgb+texture2D(tScene,lensUv+vec2(0.,px.y)).rgb+texture2D(tScene,lensUv-vec2(0.,px.y)).rgb;
 vec3 c=center+(center*4.-n)*uSharpen;
 vec3 bloom=texture2D(tBloom0,uv).rgb*.38+texture2D(tBloom1,uv).rgb*.30+texture2D(tBloom2,uv).rgb*.20+texture2D(tBloom3,uv).rgb*.12;
 float sx=px.x*1.55;
 vec3 streak=texture2D(tBloom0,uv+vec2(sx*2.,0.)).rgb+texture2D(tBloom0,uv-vec2(sx*2.,0.)).rgb;
 streak+=texture2D(tBloom0,uv+vec2(sx*6.,0.)).rgb*.72+texture2D(tBloom0,uv-vec2(sx*6.,0.)).rgb*.72;
 streak+=texture2D(tBloom0,uv+vec2(sx*14.,0.)).rgb*.42+texture2D(tBloom0,uv-vec2(sx*14.,0.)).rgb*.42;
 c+=bloom*uBloomStrength+streak*vec3(.52,.72,1.08)*uStreak*.055;
 c+=texture2D(tBloom1,uv).rgb*vec3(1.,.32,.16)*uHalation;
 c*=uExposure;c+=uFlash;c=aces(c);
 c*=uGain;c+=uLift;c=max(c,0.);
 float lum=dot(c,vec3(.2126,.7152,.0722));c=mix(vec3(lum),c,uSaturation);
 c=(c-.5)*uContrast+.5;c=max(c,0.);
 c=pow(c,vec3(1./2.2));c*=uTint;
 float scan=1.-uScanline*.08*(.5+.5*sin(vUv.y*1800.));
 float vig=1.-uVignette*smoothstep(.16,.82,length(vUv-.5));
 c*=scan*vig;
 float luma=dot(c,vec3(.2126,.7152,.0722));
 float grain=(hash(gl_FragCoord.xy+fract(uTime)*173.)-.5)*uGrain*(.55+.45*(1.-luma));
 c+=grain;
 c+=(hash(gl_FragCoord.xy*1.37+fract(uTime*3.1)*91.)-.5)*uDither;
 gl_FragColor=vec4(clamp(c,0.,1.),1.);
}`;

interface BloomLevel { rt: THREE.WebGLRenderTarget; temp: THREE.WebGLRenderTarget }

export class PostChain {
  private quad: THREE.Mesh;
  private camera = new THREE.OrthographicCamera(-1,1,1,-1,0,1);
  private current: THREE.WebGLRenderTarget;
  private previous: THREE.WebGLRenderTarget;
  private combined: THREE.WebGLRenderTarget;
  private bloom: BloomLevel[] = [];
  private transition: THREE.ShaderMaterial;
  private bright: THREE.ShaderMaterial;
  private blur: THREE.ShaderMaterial;
  private final: THREE.ShaderMaterial;
  private width = 1; private height = 1;
  constructor(private renderer: THREE.WebGLRenderer) {
    const opts = { type: THREE.HalfFloatType, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, depthBuffer: true, samples: 4 };
    this.current = new THREE.WebGLRenderTarget(1,1,opts);
    this.previous = new THREE.WebGLRenderTarget(1,1,opts);
    this.combined = new THREE.WebGLRenderTarget(1,1,{ type: THREE.HalfFloatType, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, depthBuffer: false });
    for (let i = 0; i < 4; i++) {
      const levelOpts = { type: THREE.HalfFloatType, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, depthBuffer: false };
      this.bloom.push({ rt: new THREE.WebGLRenderTarget(1,1,levelOpts), temp: new THREE.WebGLRenderTarget(1,1,levelOpts) });
    }
    this.transition = new THREE.ShaderMaterial({vertexShader:vertex,fragmentShader:transitionFragment,uniforms:{tCurrent:{value:null},tPrevious:{value:null},uMix:{value:1},uGlitch:{value:0},uTime:{value:0},uMode:{value:0}},depthTest:false,depthWrite:false});
    this.bright = new THREE.ShaderMaterial({vertexShader:vertex,fragmentShader:brightFragment,uniforms:{tInput:{value:null},uThreshold:{value:.62}},depthTest:false,depthWrite:false});
    this.blur = new THREE.ShaderMaterial({vertexShader:vertex,fragmentShader:blurFragment,uniforms:{tInput:{value:null},uDirection:{value:new THREE.Vector2()}},depthTest:false,depthWrite:false});
    this.final = new THREE.ShaderMaterial({vertexShader:vertex,fragmentShader:finalFragment,uniforms:{
      tScene:{value:null},tBloom0:{value:null},tBloom1:{value:null},tBloom2:{value:null},tBloom3:{value:null},
      uTime:{value:0},uGrain:{value:.025},uVignette:{value:.32},uScanline:{value:0},uAberration:{value:.3},uExposure:{value:1},uLens:{value:.015},uSharpen:{value:.04},uStreak:{value:.05},
      uBloomStrength:{value:.42},uHalation:{value:.12},uSaturation:{value:1},uContrast:{value:1.04},uLift:{value:0},uGain:{value:1},uFlash:{value:0},uDither:{value:1/255},
      uRoll:{value:0},uZoom:{value:1},uWarpX:{value:0},uWarpY:{value:0},uTint:{value:new THREE.Color(1,1,1)},
      uResolution:{value:new THREE.Vector2(1,1)},
    },depthTest:false,depthWrite:false});
    this.quad = new THREE.Mesh(new THREE.PlaneGeometry(2,2),this.transition);
  }
  resize(w: number,h: number) {
    this.width=w;this.height=h;
    this.final.uniforms.uResolution.value.set(w,h);
    this.current.setSize(w,h);this.previous.setSize(w,h);this.combined.setSize(w,h);
    let bw=w,bh=h;
    for (const level of this.bloom) {
      bw=Math.max(1,Math.floor(bw/2));bh=Math.max(1,Math.floor(bh/2));
      level.rt.setSize(bw,bh);level.temp.setSize(bw,bh);
    }
  }
  renderScene(scene: THREE.Scene,camera: THREE.Camera) {
    this.renderer.setRenderTarget(this.current);this.renderer.clear();this.renderer.render(scene,camera);
  }
  savePrevious(scene: THREE.Scene,camera: THREE.Camera) {
    this.renderer.setRenderTarget(this.previous);this.renderer.clear();this.renderer.render(scene,camera);
  }
  present(t:number,mix:number,glitch=0,mode=0) {
    const r=this.renderer;
    let sceneTex=this.current.texture;
    if (mix < 0.9999) {
      this.quad.material=this.transition;this.transition.uniforms.tCurrent.value=this.current.texture;this.transition.uniforms.tPrevious.value=this.previous.texture;this.transition.uniforms.uMix.value=mix;this.transition.uniforms.uGlitch.value=glitch;this.transition.uniforms.uTime.value=t;this.transition.uniforms.uMode.value=mode;
      r.setRenderTarget(this.combined);r.render(this.quad,this.camera);
      sceneTex=this.combined.texture;
    }
    this.quad.material=this.bright;this.bright.uniforms.tInput.value=sceneTex;
    r.setRenderTarget(this.bloom[0].rt);r.render(this.quad,this.camera);
    this.quad.material=this.blur;
    for (let i=0;i<this.bloom.length;i++) {
      const level=this.bloom[i];
      const source=i===0?this.bloom[0].rt.texture:this.bloom[i-1].rt.texture;
      this.blur.uniforms.tInput.value=source;this.blur.uniforms.uDirection.value.set(1/Math.max(1,level.temp.width),0);
      r.setRenderTarget(level.temp);r.render(this.quad,this.camera);
      this.blur.uniforms.tInput.value=level.temp.texture;this.blur.uniforms.uDirection.value.set(0,1/Math.max(1,level.rt.height));
      r.setRenderTarget(level.rt);r.render(this.quad,this.camera);
    }
    this.quad.material=this.final;this.final.uniforms.tScene.value=sceneTex;
    this.final.uniforms.tBloom0.value=this.bloom[0].rt.texture;this.final.uniforms.tBloom1.value=this.bloom[1].rt.texture;this.final.uniforms.tBloom2.value=this.bloom[2].rt.texture;this.final.uniforms.tBloom3.value=this.bloom[3].rt.texture;
    this.final.uniforms.uTime.value=t;
    r.setRenderTarget(null);r.render(this.quad,this.camera);
  }
  setQuality(q:PostQuality) {
    const f=this.final.uniforms;
    if(q.grain!==undefined)f.uGrain.value=q.grain;
    if(q.vignette!==undefined)f.uVignette.value=q.vignette;
    if(q.scanline!==undefined)f.uScanline.value=q.scanline;
    if(q.aberration!==undefined)f.uAberration.value=q.aberration;
    if(q.exposure!==undefined)f.uExposure.value=q.exposure;
    if(q.threshold!==undefined)this.bright.uniforms.uThreshold.value=q.threshold;
    if(q.lens!==undefined)f.uLens.value=q.lens;
    if(q.sharpen!==undefined)f.uSharpen.value=q.sharpen;
    if(q.streak!==undefined)f.uStreak.value=q.streak;
    if(q.bloom!==undefined)f.uBloomStrength.value=q.bloom;
    if(q.halation!==undefined)f.uHalation.value=q.halation;
    if(q.saturation!==undefined)f.uSaturation.value=q.saturation;
    if(q.contrast!==undefined)f.uContrast.value=q.contrast;
    if(q.lift!==undefined)f.uLift.value=q.lift;
    if(q.gain!==undefined)f.uGain.value=q.gain;
    if(q.tint)f.uTint.value.setRGB(q.tint[0],q.tint[1],q.tint[2]);
  }
  setMotion(x:number,y:number,roll:number,zoom:number,flash:number) {
    const f=this.final.uniforms;
    f.uWarpX.value=x;f.uWarpY.value=y;f.uRoll.value=roll;f.uZoom.value=Math.max(1,zoom);f.uFlash.value=flash;
  }
  dispose(){for(const t of [this.current,this.previous,this.combined])t.dispose();for(const l of this.bloom){l.rt.dispose();l.temp.dispose();}for(const m of [this.transition,this.bright,this.blur,this.final])m.dispose();this.quad.geometry.dispose();}
}
