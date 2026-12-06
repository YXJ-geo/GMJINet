function [Tp]=RTP_Za2Za_vert(T,D,I,D0,I0,cellgrid)
% function: Transpose the total magnetization intensity to pole
% Input----------                                             ^ X   
% T: the total magnetization intensity(unit:nT)               |
% D: the declination of magnetism, usually D=D0,     ---------|------->Y
%    (Vertical Up is the X...                                 | 
%    postive direction,Horizonal Right direction is Y positive
%     direction, anticlolck is negative angel, clockwise is positive, 
%    downward is positive)!(unit:degree, -180<=D<=180)
% I: the inclination of magnetism, usually I=I0 (unit:degree, -90<=I<=90)
% D0: the declination of geomagnetic(unit:degree, -180<=D0<=180)
% I0: the inclination of geomagnetic(unit:degree, -90<=I<=90)
% cellgrid: xint or yint , it must be xint=yint, square cell (unit:m);
% Output----------
% Tp: total magnetization intensity to pole(unit: nT)
% 
% v1.0 by xiaof@jlu.edu.cn 2015.6.3
% ref:���»�������ԣ���������ŷ���̽�������������ʳ����磬2009,p233
% 

[nr,nc]=size(T); M=floor(log2(nr))+2; M=2^M; N=floor(log2(nc))+2; N=2^N;
npts=max(M,N);
arc=pi/180;
ll=cos(I*arc)*cos(D*arc);  mm=cos(I*arc)*sin(D*arc); nn=sin(I*arc);
ll0=cos(I0*arc)*cos(D0*arc);  mm0=cos(I0*arc)*sin(D0*arc); nn0=sin(I0*arc);
T0=EnlargeArray(T,npts,npts);
TT=fft2(T0); TTT=TT;
dv=2*pi/(cellgrid*(npts-1)); du=dv;  % unit: 1/m
M2=floor(npts/2)+1;
for row=1:1:npts        % A
    if row>=1 && row<=M2
        u=du*(row-1);
    else
        u=du*(row-1-npts);
    end
    for col=1:1:npts
        if col>=1 && col<=M2
            v=dv*(col-1);
        else
            v=dv*(col-1-npts);
        end
        if row==1 && col==1
            freq=1;
        else
            s=sqrt(u*u+v*v);
%             freq=s*s/((1i*(ll*u+mm*v)+nn*s)*(1i*(ll0*u+mm0*v)+nn0*s));
            freq=s/(1i*(ll*u+mm*v)+nn*s);

        end
        TTT(row,col)=TT(row,col)*freq;
    end
end
WW=ifft2(TTT);
Tp=real(RecoverArray(WW,nr,nc));

function [gmn]=EnlargeArray(g,m,n)
[M,~]=size(g);
gmn=zeros(m,n);
gm=zeros(M,n);
for r=1:1:M
    gm(r,:)=EnlargeLine(g(r,:),n); % firstly ,enalarge along line!!
end
for c=1:1:n
   aa=EnlargeLine(gm(:,c),m);
   for cc=1:1:m
       gmn(cc,c)=aa(cc);
   end
end

%+++++++++++++++++++++++++++++++++++++++++++++++++

function [gn]=EnlargeLine(g,n)
m=numel(g);
x=floor((n-m)/2);  % number of left enlarge points, x=quarter of a sine cycle
y=n-x-m; % y==quarter of a cosine cycle
gn=zeros(1,n);
for k=1:1:x
    gn(k)=g(1)*sin(2*pi*(k-1)/(4*x)); % left enlarge
end
for k=m+x+1:1:n
    gn(k)=g(m)*cos(2*pi*(k-m-x)/(4*y)); % right enlarge
end
for k=x+1:1:x+m
    gn(k)=g(k-x); % middle 
end

%++++++++++++++++++++++++++++++++++++++++++++++++++

function [gmn]=RecoverArray(g,m,n)
% [gmn]=RecoverArray(g,m,n)-- resize array g from size(g) to gmn(m,n)
% related to function EnlargeArray
[M,N]=size(g);% M>=m N>=n
x=floor((M-m)/2);  % start row number of RecoverArray
y=floor((N-n)/2);  % start column number of RecoverArray
gmn=zeros(m,n);
for k=1:1:m
    for t=1:1:n
        gmn(k,t)=g(x+k,y+t); % abstract the middle of g to gmn.
    end
end
