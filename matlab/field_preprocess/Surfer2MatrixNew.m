function [A,rows,cols,xmin,xstep,xmax,ymin,ystep,ymax,zmin,zmax]=Surfer2MatrixNew(filename)
%function: Convert a surfer file(*.grd) to matrix A
% Input:
% filename:  Surfer6 Text Grid��*.grd��
% Output:
% A : matrix data in *.grd
% rows,cols: size of A
% xmin,xstep,xmax: the horizontal coordiante of A
% ymin,ystep,ymax: the vertical coordiante of A
% zmin,zmax: the Minimal & Maximal of A
% 
% ver 1.1 by xiaof@jlu.edu.cn 2017.9.14
% add output parameters:
% rows,cols,xmin,xmax,ymin,ymax,zmin,zmax
% ver 1.2 by xiaof@jlu.edu.cn 2020.11.28
%         add xstep, ysetp
fid=fopen(filename,'r');
fgetl(fid);  % exclude 'DSAA'
cols=fscanf(fid,'%i ',1); rows=fscanf(fid,'%i ',1); % read column,row
xmin=fscanf(fid,'%f ',1); xmax=fscanf(fid,'%f ',1); % read xmin,xmax
ymin=fscanf(fid,'%f ',1); ymax=fscanf(fid,'%f ',1); % read ymin,ymax
zmin=fscanf(fid,'%f ',1); zmax=fscanf(fid,'%f ',1); % read zmin,zmax
A=zeros(rows,cols);
for k=1:1:rows
    for t=1:1:cols
        z=fscanf(fid,'%f ',1);
        A(k,t)=z;
    end
end
fclose(fid);
xstep=(xmax-xmin)/(cols-1);
ystep=(ymax-ymin)/(rows-1);