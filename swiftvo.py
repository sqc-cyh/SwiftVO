import numpy as n
class Agent:
 D=N=O=u=r=w=c=d=o=H=G=P=Q=V=F=0;J=B=p=None;R=S=0;a=1;b=x=y=h=l=q=i=j=k=t=U=Y=Z=0
 def step(s,r):
  def ema(v,x,k=64):return ((k-1)*v+x)/k
  T0=r[:144,:,1].reshape(4,36,512).mean(1)
  T0[:,1:-1]=(T0[:,:-2]+2*T0[:,1:-1]+T0[:,2:])/4
  r=r[:,:,1]
  t=r.reshape(4,72,128,4).mean((1,3))
  def vote(P,T,i,j,k,m):
   d=P[:,i+(j+1)//2]-T[:,i-j//2]
   d=(d*d).reshape(len(P),len(j),k,-1).mean(3)+1
   e=d[:,:-2]-d[:,2:]
   c=d[:,:-2]+d[:,2:]-2*d[:,1:-1]
   return 1/(d+.16*d.mean(1)[:,None])**m,e/(2*n.maximum(abs(e),c)+1e-9)
  def mid(w,e,j,k):
   e=e*w[:,1:-1]
   return ((w[:,k+1:]-w[:,k-1::-1])*j[k+1:]).sum(1),(e[:,k:]+e[:,k-2::-1]).sum(1)+e[:,k-1]
  def pair(prev):
   i=n.arange(112)+8
   j=n.arange(-6,7)[:,None]
   w,e=vote(prev,t,i,j,8,6)
   z,u=mid(w,e,j,6)
   z+=u
   z=z/w.sum(1)/128
   g=z[:2].mean()
   z=z[2:]-g
   h=4*(z[:,:4]-z[:,4:]).mean()
   l=2*z.mean()
   a=(w.max(1)/w.sum(1)).mean()-.5
   return g,h,l,a
  if s.B is None:s.B=[t]*12
  R0=[pair(s.B[-i]) for i in (1, 4, 12)]
  s.B=s.B[1:]+[t]
  t=r.reshape(18,16,512).mean(1)
  H=abs(t[:,1:]-t[:,:-1])
  U=H[:9].mean()/(H.mean()+.01)-1
  R=r[::4,::4]*1.
  X=abs(R[:,1:]-R[:,:-1]).mean()
  Y=X/(X+abs(R[1:]-R[:-1]).mean()+.01)-.5
  R=r.reshape(288,8,64)
  if s.p is None:s.p=R
  i=n.arange(272)+8
  j=n.arange(-8,9)[:,None]
  d=s.p.mean(2)[i+j]-R.mean(2)[i-j]
  w=1/((d*d).mean(1)+1)**8
  h=((w[9:]-w[7::-1])*j[9:]).sum(0)/w.sum(0)
  B=(n.arange(8)+.5)/8-.5
  A=(B*h).sum()/(B*B).sum()/256
  F=h.mean()/256
  J=(h[:4].mean()-h[4:].mean())/256
  h=(h+8.5).astype(int)-8
  def f(T,h):
   t=T[n.minimum(287,n.maximum(0,n.arange(288)[:,None]+h)),n.arange(8)].reshape(18,16,512).mean(1)
   t[:,1:-1]=(t[:,:-2]+t[:,2:]+2*t[:,1:-1])/4
   return t
  P=f(s.p,h)
  t=f(R,-h)
  s.p=R
  i=n.arange(480)+16
  j=n.arange(-30,31)[:,None]
  w,e=vote(P,t,i,j,30,8)
  p=(w/w.sum(1)[:,None]).sum((0,2))
  p[1:-1]=(p[:-2]+p[2:]+2*p[1:-1])/4
  w[:9]*=(1+p[:,None])**4
  S=w.sum(1)
  z,u=mid(w,e,j,30)
  z=z/S/512+u/S/512
  z+=A*(n.arange(18)[:,None]-8.5)/32
  m=(w.max(1)/S)**2
  Z=m[9:].mean()-m[:9].mean()
  x=(n.arange(30)-14.5)/32
  y=(n.arange(9)[:,None]+.5)/9
  c=.0007+.4*abs(z).mean()
  def f(a,b,u):
   q=u
   for i in range(4):
    h=(a*b*q).sum()/((a*a*q).sum()+1e-8)
    q=u/(1+((a*h-b)/c)**2)
   return h
  a=1+x*x
  g=f(a,z[:9],m[:9])
  u=f(a,z[:4],m[:4])
  b=f(a[9:21],z[:9,9:21],m[:9,9:21])
  o=f(a,z,m)
  d=f(a,z[9:],m[9:])
  w=f(-2*x[:15]*y,z[9:,:15]-z[9:,:14:-1],m[9:,:15]*m[9:,:14:-1])
  C=f(-x,z-g*a,m)
  L=f(-x,z[:9]-g*a,m[:9])
  V=z[9:]-g*a
  h=f(-x*y,V,m[9:])
  for i in range(2):
   l=f(y,V+x*y*h,m[9:])
   h=f(-x*y,V-l*y,m[9:])
  x=x[:15]
  a=a[:15]
  W=m[:,:15]*m[:,:14:-1]
  E=(z[:,:15]+z[:,:14:-1])/2
  D=(z[:,:15]-z[:,:14:-1])/2
  R=W/(1+(D/c)**2)
  G=f(a,E[:9],R[:9])
  H=f(-x*y,D[9:],W[9:])
  T=f(y,E[9:]-G*a,W[9:])
  r=abs(g)+.25*(abs(h)+abs(l))
  v=r+1e-9
  q=abs(g)/v-.5
  q=s.q=s.q+min(1,r)*(q-s.q)
  e=min(1,r*5)
  i=s.i
  s.i+=e*(g/v-i)
  j=s.j
  s.j+=e*(l/v-j)
  e=min(1,r*0.5)
  k=s.k
  s.k+=e*(g/v-k)
  t=s.t
  s.t+=e*(l/v-t)
  U=s.U=ema(s.U,U)
  Y=s.Y=ema(s.Y,Y)
  Z=s.Z=ema(s.Z,Z)
  e=h/(r*r+1e-9)
  f=l*e
  e=g*e
  P=abs(i-k)+abs(j-t)
  Q=r/(r+.01)
  X0=n.array([g,h,l])
  if h or l:
   h=s.h=(7*s.h+h)/8
   l=s.l=(7*s.l+l)/8
  else:s.h=s.l=0
  I=b-g
  O=o-g
  K=d-g
  M=U,Y,Z
  N=i,j,k,t,e,f
  def p(X,*Y):return [b*a for a in X for b in Y]
  def z(r,x,w,t):
   for a,b,c in zip(x,w[::2],w[1::2]):
    j=(b-33)*93+c-33
    if j<8000:j=j//8*32+j%8+4
    else:j=(j-8000)*93+t[0]-33;t=t[1:]
    r+=a*((1-2*(j%2))*(j//32)/10**(j//2%16))
   return r
  D0,D1,D2=[],[],[]
  for (a0,b0,c0,d0),n0 in zip(R0,(1,4,12)):
   u0=(1 if r else 0)/n0
   a0,b0,c0=a0*u0,b0*u0,c0*u0
   D0+=[a0,c0,a0*q,c0*q,g*d0,l*d0]
   D1+=[b0,b0*q,h*d0,C*d0,a0*i,c0*j]
   D2+=[a0,c0,c0*q,l*d0,b0*i,b0*j]
  s.R=ema(s.R,X0)
  s.S=ema(s.S,abs(X0))
  a1,b1,c1=s.R/(s.S+.0001)
  d1=abs(s.R).sum()/(s.S.sum()+.0001)
  E1=abs(a1),b1,abs(c1),d1
  E2=a1,c1
  if s.J is None:
   s.J=[T0]*12
   s.W=[0]*12
  s.W=s.W[1:]+[g]
  def check(m):
   t0=n.array(s.W[-m:]).sum()
   x0=n.arange(384)+64
   y0=1+((x0-255.5)/512)**2
   k0=(n.minimum(100,n.maximum(-100,512*t0*y0))+100.5).astype(int)-100
   j0=n.arange(-8,9)[:,None]
   i0=k0+j0
   w0,l0=vote(s.J[-m],T0,x0,i0,24,6)
   w0/=w0.sum(1)[:,None]
   p0=w0.mean((0,2))
   p0[1:-1]=(p0[:-2]+2*p0[1:-1]+p0[2:])/4
   w0*=(.03+p0[:,None])**3
   w0/=w0.sum(1)[:,None]
   a0=(l0*w0[:,1:-1]).sum(1)
   z0=((w0*j0).sum(1)+a0+k0.reshape(24,16).mean(1))/y0.reshape(24,16).mean(1)/512-t0
   f0=w0.max(1)
   v0=(z0*f0).sum()/(f0.sum()+1e-9)
   b0=1 if r and abs(t0)<.16 else 0
   return b0*v0/m,b0*z0.mean()/m,b0*z0[:2].mean()/m,b0*z0[:,6:18].mean()/m,b0*(f0.mean()-.5),b0*t0/m
  H0=[check(m) for m in (4,12)]
  s.J=s.J[1:]+[T0]
  Y0=[]
  for a0,b0,c0,d0,e0,f0 in H0:Y0+=p((1,q,e0),a0,b0,c0,d0)+p([e0],g,l,O,f0)
  X1=n.array(H0)
  s.P=ema(s.P,X1[:,0],32)
  s.Q=ema(s.Q,abs(X1[:,0]),32)
  s.V=ema(s.V,abs(X1[:,2]-X1[:,3]),32)
  s.F=ema(s.F,X1[:,4],32)
  A1=s.P/(s.Q+.00001)
  M1=(*abs(A1),*(.0003/(s.V+.0003)),*s.F)
  s.H=ema(s.H,X0,8)
  s.G=ema(s.G,abs(X0),8)
  a2,b2,c2=(s.H-s.R)/(s.G+s.S+.0001)
  B2=a2,c2
  E3=(*((s.G-s.S)/(s.G+s.S+.0001)),abs(a2),b2,abs(c2),abs(X1[0,5])/(abs(X1[0,5])+.01),1 if X1[1,4] else 0)
  s.c=ema(s.c,abs(X0-s.d),16)
  s.d=X0
  s.o=ema(s.o,abs(X0-s.R))
  E4=(*(s.c/(s.G+.0005)),*(s.o/(s.S+.0005)),*(s.G/(s.G+.003)),*(s.S/(s.S+.003)))
  a3,b3,c3=(X0-s.H)/(abs(X0)+s.G+.0005)
  B4=a3,c3
  a5,b5,c5=X0/(abs(X0)+s.G+.0005)
  v5=n.array([a5,b5,c5])
  r5=n.array([a5*c5,abs(a5),b5,abs(c5),*(v5*s.w),a5*b5,b5*c5])
  s.w=v5
  s.u=ema(s.u,r5,8)
  s.r=ema(s.r,r5)
  E5=(*s.u[:7],*s.r[:7])
  B5=(*s.u[7:],*s.r[7:])
  s.D=ema(s.D,r5,256)
  s.N=ema(s.N,X0,256)
  s.O=ema(s.O,abs(X0),256)
  a6,b6,c6=s.N/(s.O+.0001)
  E6=(*s.D[:7],*(s.u[:7]*s.r[:7]),*(s.r[:7]*s.r[:7]),*abs(s.u[7:]),*abs(s.r[7:]),abs(a6),b6,abs(c6),*(s.O/(s.O+.003)))
  B6=(*s.D[7:],*(s.u[7:]*abs(s.r[7:])),*(s.r[7:]*abs(s.r[7:])),a6,c6)
  g,h,l=z(g,[g,g*q,l,l*q,u-g,I,O,K,I*q,O*q,K*q]+p(M,g,l,I,O,K)+[A,J,A*q,J*q,A*Z,G-g,(G-g)*q,T,T*q]+p(N,h,C,w,F)+p((P,Q),g,l,I,O,K,A)+D0+p(E1,g,l,I,O)+p(E2,h,C)+Y0+p(M1,g,l,O)+p(A1,h,C,w)+p(E3,g,l,O)+p(B2,h,C,w)+p(E4,g,l,I,O)+p(B4,h,C,w)+p(E5,g,l,I,O)+p(B5,h,C,w)+p(E6,g,l,I,O)+p(B6,h,C,w),b'Zyn3,=/|.M4Dj\'9V?s4[?6,$vD:L687&.YrO5uoT.x"t0Iw=W;)c2x-?39<}2G<]w(tV@h?:;R:xHppR+Q@J=Om{r`0+T-Gw@P*?WfuRO8Sc#2D7,-TQ<o0X:/WnsR>dkSBP2Vf"\'[<t5Q780"Ll57-GNB/gmy+(p+KR4cPpiu3gL<XI,zw#\'F-M*tQey;*\\KI"D"$*}-MXB6*#8t4.TrYKk+zGE0//#_uw-0VC1E=wa4zwOFATtdlJe>S-^3J]x=mwMwi.34zw)x!Dl5n)t.!Z@ZvDg;Rw#4vh2/l)ui}bVNm)sE@:_&r91a+Jv?[64Jy"GTAb9,N@y.CM.i->kN`uQHIAY8\\1#7,5gf+1:kV0h:tAE4E4*TF`3,KK;9$)w031;+|.[^<bW-m,t/FBv-U="v%"w*F$,eJ7v]h,/."<t/,d&t^Ka$2mS+I"TJW+S*_*7/f\\7##%ELM6&.Z3J6c/y*o+"+:sd;,H`q\\HEfM?G;T+z)kN{>[1J_N-4){)lBG#?AKJI\';Dw+R147O*7+Q)q/#+3&@,C5G2g*?B<syB&5P3/DbD/7@_H0A.zua4URg0k2?"]DmE8w$13>[Z(*5[:V3-O-6),PG2.nj8)k|Ic>M+T.Y1[;:=7+Y-PAlM-B-0z),Cd7%){1l6z[\\y6tW+r>zLO7UATqchs9<0aWm14E?$S>H1L,&fp:%zS8kC"]`qfIt5o2|My,ENk6KQl=0746A&`-F1R5N2F0h==T{*-K`wlwa@2uY8!Ep,u${_w0>G\'0!2\'k\\D%6`?lJ]Qdw*+XiCV:XaK7eVAL;iPZ2_)k39B>w#y=1%w-wN)l39Zv73>LJ9#7q44G2n_?aE1%+qU:+:,1u;*!6LoY3d*H"<>u64+*"4>U$S\\81LEOuq1c7;,D+yG#0@kb@.r0G>.QdVBK/71(1-TOgR',b'QSDC"]HA644BfuB>]YcIb%'),z(h,[h*q,w,C,L,w*q,C*q,L*q]+p(M,h,C,w)+[F,F*q,F*Z,H,H*q]+p(N,g,l,O)+p((P,Q),h,C,w,F)+D1+p(E1,h,C,w)+p(E2,g,l,O)+p(M1,h,C)+p(A1,g,l,I,O)+p(E3,h,C)+p(B2,g,l,I,O)+p(E4,h,C,w)+p(B4,g,l,I,O)+p(E5,h,C,w)+p(B5,g,l,I,O)+p(E6,h,C,w)+p(B6,g,l,I,O),b'Jp#(,;0*/}/-Uz1^-7oz*fb\'#aS-tw,0i%)s7%xj2of-Ub5fUI+[0o-0w#w2\'}^]-m0"&eYSpz+T?]:yC;/Goj6Zi$k4-!yI3$.E"<MYahBC?7W_kjN%h"6N7o/o,<.sBb-k?ifG+#%u^=x/Qw-4Qf:W+!*&#L](7xl`ouKF">Wq"?.Mh;xKE*FE7e4hj@<xvw)C"<+V7:3B4O8"-p-`1|LW4<QH&Z+Y>j!k\\w@3"5R2:Zj9=BSauG8[f_:fLn"$7f%(/p"<$l.T/\')fR"4G,q3ku*#:"\'",H$0aQU+I?66:*s,>;:&*\'n!zeiUh,"1#,Dpj/VQufM#H]h3<Ox1L)z@KeRAEqV+0*/;Z=@,l1{-EtYRN>u2wsJ4#TlR?2vF24<(p"M[2FBRnKIw\'@c:(+/AV,j1b)jROLJXRVu,u?x3a*/8(C_+93B.aH&+rU@w)M5"E50a[I":_.R0`/%[,;27ON3)kgx,",uNk%%V:+!UHd>,M=_X"W-_XKj0XK_FD%oAL*FTe:]+27L=6*$Xnw&?lMm/d@GPi$zGU,et]-H;Bj&.+C9:_392L,+EH43w_+o9bDn6`i]bP0k5\'5h,=jK:^&;RA@h.\\u$,^\\hOo2o?@GIBhr{*>_8\'n),"\\@:+b+:*V/}*WR_^@?X]i+7R_L,uqxIx(P)w\'wWweq\\F8w2xa*43owswJ6ui54D)j.d7?pR?P',b'zdP.H]06j8-*p?JNUt8'),z(l,[l,l*q,O,K*q]+p(M,l,O)+[A,J,A*q,T,T*q,G-g]+p(N,h,C)+p((P,Q),l,O,A)+D2+p(E1,l,O)+p(E2,h,C)+p(M1,l)+p(A1,h,C,w)+p(E3,l)+p(B2,h,C,w)+p(E4,l,O)+p(B4,h,C,w)+p(E5,l,O)+p(B5,h,C,w)+p(E6,l,O)+p(B6,h,C,w),b',sEG>(;TDG*lL.w-NMBF+"?@/04/l/,$S]Y/%W&Cyt?x8+\'5],SEIh-i*AR7ur,,;h/m!+"a*!.R;%)}2A-"#b*owT,/9F.U9e2w*X7W,<w*+I?l=zW%I&w)CV9mAX"/S,TVe2N..r_GDP*xLaWZ>WG)."(;,o$<AXoJF>I]Bb9m@E9n)e-q6:.y?oNk3l"$"$5p0Y;y+v-5Dm/{ZZ6{5huo?&QQ7}=.*^Ph1h0K*(cf%Gx{,=.Y#@8xC,D%$**\\3?4[Z.X/Y3h_@8w\'4=Xg2NZg$+cXG=+hG6umM"wU95.S+l-bV,"GE*TH>T/}Xi>G(19q]@ZD7&--Bf+p)!XG,BwZQ|Qa*ejt<DOdFj/S2pYQod:|B-x#Fix85uazis*=w\'5%b^?\\?sw(w+x9-My2+2A{G7/cMY*w*.+7D/*<"mLR@\\LU00O4a=5ULFv:2&b02G+jC1FTCb.0:F-O_V)t)4+(/5?v2,*/#|8#G)E#3f*2',b'"o`95m/9iZYPp;]_')
  a,b=s.a,s.b
  c=(1+g*g)**.5
  x,y=a,b
  a,b=s.a,s.b=(a-b*g)/c,(b+a*g)/c
  s.x+=((b+y)*h+(a+x)*l)/2;s.y+=((a+x)*h-(b+y)*l)/2
  return n.array([[a,0,b,s.x],[0,1,0,0],[-b,0,a,s.y],[0,0,0,1]])
