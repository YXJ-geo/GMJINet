clc
clear
close all

%% Grid definition
% For convenience, the subsurface was evenly divided into 16 x 32 x 32 = 16,384 cubes with 50 m sides
%
nsx = 64; 
nsy = 48; 
nbz = 32;
nx = nsx;
ny = nsy;
% Cell size
len = 30;
leny = 1;
lenz = 1;
% Z coordinate of the observation points
z = -0.1;
% Distance between first and last grid points along X, Y
Xrange = [len/2 nsx*len-len/2]; 
Yrange = [len/2 nsy*len-len/2]; 
% True distances along X, Y, Z
Xsrange = [0 nsx*len];
Ysrange = [0 nsy*len];
Zsrange = [0 nbz*len];
% X, Y coordinates of observation points (cell centres)
Xobserved = linspace(Xrange(1),Xrange(2),nx);
Yobserved = linspace(Yrange(1),Yrange(2),ny);
% X, Y, Z coordinates of grid boundary points
position_nsx = linspace(Xsrange(1),Xsrange(2),nsx+1);
position_nsy = linspace(Ysrange(1),Ysrange(2),nsy+1); 
position_nbz = linspace(Zsrange(1),Zsrange(2),nbz+1); 

G = zeros(nx * ny, nsx * nsy * nbz); 
UGC = 6.67 * 10 ^ -11; % m^3 / (kg¡¤s^2)
%% Compute G
tic
for i1 = 1:nx
    for i2 = 1:ny
        
        x = Xobserved(i1);
        y = Yobserved(i2);
      
        for j1 = 1:nsx
            for j2 = 1:nsy
                for j3 = 1:nbz
                    
                    x1 = position_nsx(j1);
                    x2 = position_nsx(j1 + 1);
                    
                    y1 = position_nsy(j2);
                    y2 = position_nsy(j2 + 1);
                    
                    z1 = position_nbz(j3);
                    z2 = position_nbz(j3 + 1);
                    
                    a1 = x - x1;
                    a2 = x - x2;
                    
                    b1 = y - y1;
                    b2 = y - y2;
                    
                    c1 = z - z1;
                    c2 = z - z2;
% Distances from grid corners to the observation points
                    r_111 = sqrt(a1 ^ 2 + b1 ^ 2 + c1 ^ 2);
                    r_112 = sqrt(a1 ^ 2 + b1 ^ 2 + c2 ^ 2);
                    r_121 = sqrt(a1 ^ 2 + b2 ^ 2 + c1 ^ 2);
                    r_211 = sqrt(a2 ^ 2 + b1 ^ 2 + c1 ^ 2);
                    r_122 = sqrt(a1 ^ 2 + b2 ^ 2 + c2 ^ 2);
                    r_212 = sqrt(a2 ^ 2 + b1 ^ 2 + c2 ^ 2);
                    r_221 = sqrt(a2 ^ 2 + b2 ^ 2 + c1 ^ 2);
                    r_222 = sqrt(a2 ^ 2 + b2 ^ 2 + c2 ^ 2);
% Gravity forward formula
                    term_111 = -1 * (a1 * log(b1 + r_111) + b1 * log(a1 + r_111) - c1 * atan((a1 * b1)/(c1 * r_111)));
                    term_112 =  1 * (a1 * log(b1 + r_112) + b1 * log(a1 + r_112) - c2 * atan((a1 * b1)/(c2 * r_112)));
                    term_121 =  1 * (a1 * log(b2 + r_121) + b2 * log(a1 + r_121) - c1 * atan((a1 * b2)/(c1 * r_121)));
                    term_211 =  1 * (a2 * log(b1 + r_211) + b1 * log(a2 + r_211) - c1 * atan((a2 * b1)/(c1 * r_211)));
                    term_122 = -1 * (a1 * log(b2 + r_122) + b2 * log(a1 + r_122) - c2 * atan((a1 * b2)/(c2 * r_122)));
                    term_212 = -1 * (a2 * log(b1 + r_212) + b1 * log(a2 + r_212) - c2 * atan((a2 * b1)/(c2 * r_212)));
                    term_221 = -1 * (a2 * log(b2 + r_221) + b2 * log(a2 + r_221) - c1 * atan((a2 * b2)/(c1 * r_221)));
                    term_222 =  1 * (a2 * log(b2 + r_222) + b2 * log(a2 + r_222) - c2 * atan((a2 * b2)/(c2 * r_222)));
                             
                    index1 = i1 + nx * (i2 - 1);
                    index2 = j1 + nsx * (j2 - 1) + nsx * nsy * (j3 - 1);
                    
                    G(index1,index2) = - UGC * (term_111 + term_112 + term_121 + term_211 + term_122 + term_212 + term_221 + term_222) * (10 ^ 5);
                    Gw(index1,index2) = - UGC * (term_111 + term_112 + term_121 + term_211 + term_122 + term_212 + term_221 + term_222) * (10 ^ 5) * (z-0.5*(z1+z2));         
                end
            end
        end
    end 
end
save('./G64x48_grav.mat', 'G','-v7.3')
save('./Gw64x48_grav.mat', 'Gw','-v7.3')
toc
