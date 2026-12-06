clc
clear
close all
filename_g =  'dg300D2_m2z.grd';
filename_m =  'Za300_Za2dt_RTP.grd';
[A,rows1,cols1,xmin1,xstep1,xmax1,ymin1,ystep1,ymax1,zmin1,zmax1] = Surfer2MatrixNew(filename_g);
[B,rows,cols,xmin,xstep,xmax,ymin,ystep,ymax,zmin,zmax] = Surfer2MatrixNew(filename_m);