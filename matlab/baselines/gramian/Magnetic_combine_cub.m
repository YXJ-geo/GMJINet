function[delta_all] = Magnetic_combine_cub()

m_M= 10;     %total magnetization intensity (A/m)
m_I= 45;     % Inclination  (Degree)
m_A= 90;      % 90-Declination

m_x0=1000;   %X coordinate of Cuboid center
m_y0=1500;   %Y coordinate of Cuboid center
m_z0=300;   %Z coordinate of Cuboid center
m_a=400;    %length of Cuboid in X direction
m_b=400;    %length of Cuboid in Y direction
m_c=400;    %length of Cuboid in Z direction

m_x1=2000;   %X coordinate of Cuboid center
m_y1=1500;   %Y coordinate of Cuboid center
m_z1=300;   %Z coordinate of Cuboid center
m_a1=400;    %length of Cuboid in X direction
m_b1=400;    %length of Cuboid in Y direction
m_c1=400;    %length of Cuboid in Z direction



C1=30;
C2=30;
cell = 100;

for i=0:C1
    for j=0:C2
        [Hax,Hay,Za,delta_T,Ta]=...
            Magnetic_Cuboid(m_M,m_I,m_A,m_x0,m_y0,m_z0,m_a,m_b,m_c,cell*j,cell*i,-50);
        delta0(i+1,j+1) = delta_T;
    end
end

for i=0:C1
    for j=0:C2
        [Hax,Hay,Za,delta_T,Ta]=...
            Magnetic_Cuboid(m_M,m_I,m_A,m_x1,m_y1,m_z1,m_a,m_b,m_c,cell*j,cell*i,-50);
        delta1(i+1,j+1) = delta_T;
    end
end
% subplot(1,2,1)
%plot_cuboid(m_x0,m_y0,-m_z0,m_a,m_b,m_c);
% plot_cuboid(m_x1,m_y1,-m_z1,m_a1,m_b1,m_c1);
% plot_cuboid(m_x2,m_y2,-m_z2,m_a2,m_b2,m_c2);
% plot_cuboid(m_x3,m_y3,-m_z3,m_a3,m_b3,m_c3);

delta_all = delta0 + delta1;
% subplot(1,2,2)
%  contourf(delta_all,10);
%colorbar;
end