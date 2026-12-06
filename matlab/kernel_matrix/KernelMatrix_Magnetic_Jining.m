clc
clear
close all
%% Grid definition
% Grid: nsx x nsy x nbz cells with lenx/leny/lenz spacing
% Observation level Z0 = -0.1 m; data are computed on the observation grid
nsx = 56; 
nsy = 64; 
nbz = 24;
nx = nsx;
ny = nsy;
% Cell size
lenx = 300;
leny = 300;
lenz = 300;
% Z coordinate of the observation points
z = -0.1;
% Distance between first and last cell centres along X, Y
Xrange = [lenx/2 nsx*lenx-lenx/2]; 
Yrange = [leny/2 nsy*leny-leny/2]; 
% Survey boundary lengths along X, Y, Z
Xsrange = [0 nsx*lenx];
Ysrange = [0 nsy*leny];
Zsrange = [0 nbz*lenz];
% X, Y coordinates of observation points (cell centres)
Xobserved = linspace(Xrange(1),Xrange(2),nx);
Yobserved = linspace(Yrange(1),Yrange(2),ny);
% X, Y, Z coordinates of grid boundary points
position_nsx = linspace(Xsrange(1),Xsrange(2),nsx+1);
position_nsy = linspace(Ysrange(1),Ysrange(2),nsy+1); 
position_nbz = linspace(Zsrange(1),Zsrange(2),nbz+1); 

G = zeros(nx * ny, nsx * nsy * nbz); 
%% Physical parameters
% Ferromagnetic susceptibility: 200 SI
% Vacuum permeability mu0 (T m / A)
miu0 = 4 * pi * 10 ^ (-7);
% Total field inclination I = 90 deg (vertical magnetization)
I = 90;
% Total field declination D = 0; magnetization points to geomagnetic north
D = 0;
% No remanence: I = I0, D = D0
% Geomagnetic inclination I0
I0 = I;
% Geomagnetic declination D0
D0 = D;
% L: M->Hax; M: M->Hay; N: M->Za projections
% Note: degrees vs radians
L = cosd(I) * cosd(D);
M = cosd(I) * sind(D);
N = sind(I);
L0 = cosd(I0) * cosd(D0);
M0 = cosd(I0) * sind(D0);
N0 = sind(I0);
%K1~K6 EL CM DN
K1 = M0 * N + M * N0;
K2 = L0 * N + L * N0;
K3 = L0 * M + L * M0;
K4 = L0 * L;
K5 = M0 * M;
K6 = -N0 * N;
%% Compute G
tic
for i1 = 1:nx
    for i2 = 1:ny
        
        x = Xobserved(i1);
        y = Yobserved(i2);
      
        for i = 1:nsx
            for j = 1:nsy
                for k = 1:nbz
                    
                    x1 = position_nsx(i);
                    x2 = position_nsx(i + 1);
                    
                    y1 = position_nsy(j);
                    y2 = position_nsy(j + 1);
                    
                    z1 = position_nbz(k);
                    z2 = position_nbz(k + 1);
                    
                    dx1 = x - x1; %m
                    dx2 = x - x2;
                    
                    dy1 = y - y1;
                    dy2 = y - y2;
                    
                    dz1 = z - z1;
                    dz2 = z - z2;
% Distances from the 8 cell corners to the observation points
                    r111 = sqrt(dx1 ^ 2 + dy1 ^ 2 + dz1 ^ 2); %m
                    r112 = sqrt(dx1 ^ 2 + dy1 ^ 2 + dz2 ^ 2);
                    r121 = sqrt(dx1 ^ 2 + dy2 ^ 2 + dz1 ^ 2);
                    r211 = sqrt(dx2 ^ 2 + dy1 ^ 2 + dz1 ^ 2);
                    r122 = sqrt(dx1 ^ 2 + dy2 ^ 2 + dz2 ^ 2);
                    r212 = sqrt(dx2 ^ 2 + dy1 ^ 2 + dz2 ^ 2);
                    r221 = sqrt(dx2 ^ 2 + dy2 ^ 2 + dz1 ^ 2);
                    r222 = sqrt(dx2 ^ 2 + dy2 ^ 2 + dz2 ^ 2);
% G formula
                    term_111 = -1 * (K1 * log(r111 + dx1) + K2 * log(r111 + dy1) + K3 * log(r111 + dz1)...
                               + K4 * atan(dx1 * dy1/(dx1 ^ 2 + r111 * dz1 + dz1 ^ 2))...
                               + K5 * atan(dx1 * dy1/(dy1 ^ 2 + r111 * dz1 + dz1 ^ 2))... 
                               + K6 * atan(dx1 * dy1/(r111 * dz1)));
                    term_112 = 1 * (K1 * log(r112 + dx1) + K2 * log(r112 + dy1) + K3 * log(r112 + dz2)...
                               + K4 * atan(dx1 * dy1/(dx1 ^ 2 + r112 * dz2 + dz2 ^ 2))... 
                               + K5 * atan(dx1 * dy1/(dy1 ^ 2 + r112 * dz2 + dz2 ^ 2))... 
                               + K6 * atan(dx1 * dy1/(r112 * dz2)));
                    term_121 = 1 * (K1 * log(r121 + dx1) + K2 * log(r121 + dy2) + K3 * log(r121 + dz1)...
                               + K4 * atan(dx1 * dy2/(dx1 ^ 2 + r121 * dz1 + dz1 ^ 2))... 
                               + K5 * atan(dx1 * dy2/(dy2 ^ 2 + r121 * dz1 + dz1 ^ 2)) ... 
                               + K6 * atan(dx1 * dy2/(r121 * dz1)));
                    term_122 = -1 * (K1 * log(r122 + dx1) + K2 * log(r122 + dy2) + K3 * log(r122 + dz2)...
                               + K4 * atan(dx1 * dy2/(dx1 ^ 2 + r122 * dz2 + dz2 ^ 2))... 
                               + K5 * atan(dx1 * dy2/(dy2 ^ 2 + r122 * dz2 + dz2 ^ 2))... 
                               + K6 * atan(dx1 * dy2/(r122 * dz2)));
                    term_211 = 1 * (K1 * log(r211 + dx2) + K2 * log(r211 + dy1) + K3 * log(r211 + dz1)...
                               + K4 * atan(dx2 * dy1/(dx2 ^ 2 + r211 * dz1 + dz1 ^ 2))... 
                               + K5 * atan(dx2 * dy1/(dy1 ^ 2 + r211 * dz1 + dz1 ^ 2))... 
                               + K6 * atan(dx2 * dy1/(r211 * dz1)));
                    term_212 = -1 * (K1 * log(r212 + dx2) + K2 * log(r212 + dy1) + K3 * log(r212 + dz2)...
                               + K4 * atan(dx2 * dy1/(dx2 ^ 2 + r212 * dz2 + dz2 ^ 2))... 
                               + K5 * atan(dx2 * dy1/(dy1 ^ 2 + r212 * dz2 + dz2 ^ 2))... 
                               + K6 * atan(dx2 * dy1/(r212 * dz2)));
                    term_221 = -1 * (K1 * log(r221 + dx2) + K2 * log(r221 + dy2) + K3 * log(r221 + dz1)...
                               + K4 * atan(dx2 * dy2/(dx2 ^ 2 + r221 * dz1 + dz1 ^ 2))... 
                               + K5 * atan(dx2 * dy2/(dy2 ^ 2 + r221 * dz1 + dz1 ^ 2))... 
                               + K6 * atan(dx2 * dy2/(r221 * dz1)));
                    term_222 = 1 * (K1 * log(r222 + dx2) + K2 * log(r222 + dy2) + K3 * log(r222 + dz2)...
                               + K4 * atan(dx2 * dy2/(dx2 ^ 2 + r222 * dz2 + dz2 ^ 2))... 
                               + K5 * atan(dx2 * dy2/(dy2 ^ 2 + r222 * dz2 + dz2 ^ 2))... 
                               + K6 * atan(dx2 * dy2/(r222 * dz2)));
                             
                    index1 = i1 + nx * (i2 - 1);
                    index2 = i + nsx * (j - 1) + nsx * nsy * (k - 1);
                    
                    G(index1,index2) = miu0 / (4 * pi) * (term_111 + term_112 + term_121 + term_122 + term_211 + term_212 + term_221 + term_222) * 10 ^ 9;         
                end
            end
        end
    end 
end
save('./G56x64_deltaT_I90_D0_Jining.mat', 'G','-v7.3')
toc
