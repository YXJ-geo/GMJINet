% 3D-joint inversion

% x_begin     The starting value of the x-coordinate of the underground grid
% y_begin     The starting value of the y-coordinate of the underground grid
% z_begin     The starting value of the z-coordinate of the underground grid
% x_end        The end value of the x-coordinate of the underground grid
% y_end        The end value of the y-coordinate of the underground grid
% z_end        The end value of the z-coordinate of the underground grid
% length_x    The total amount of grid in the X direction
% length_y    The total amount of grid in the Y direction
% length_z    The total amount of grid in the Z direction

% m_a   Length of Cuboid in X direction
% m_b   Length of Cuboid in Y direction
% m_c   Length of Cuboid in Z direction

% dx     X direction interval of the observed data
% dy     Y direction interval of the observed data
% datax_begin     The starting value of the x-coordinate of the observed data
% datay_begin     The starting value of the y-coordinate of the observed data
% dataz_begin     The starting value of the z-coordinate of the observed data
% nx                    The total amount of data in the X direction of the observed data
% ny                    The total amount of data in the Y direction of the observed data

% d      Observation data
% m     The magnetization distribution obtained by inversion

% if dataz_begin is negative, the observation surface is above z=0
% The value of the diagonal elements of the preoptimized matrix is related to the buried depth of the element
%%
% Program begin
clc;
clear;

% Reading model Data
% d_data_G = Gravity_combine_cub();
% d_data_M = Magnetic_combine_cub();
% [ny, nx] = size(d_data_G);
% d_obs_G = zeros(ny*nx, 1);
% d_obs_M = zeros(ny*nx, 1);
% 
% for i = 1 : ny
% for j = 1 : nx
%     d_obs_G((i-1) * nx + j) = d_data_G(i,j); 
%     d_obs_M((i-1) * nx + j) = d_data_M(i,j); 
% end
% end

num = 4558;

path_val_grav = '../Forward_modeling/Generate_data/data56x64_Jining_den0.6mag27(I90_D0,rand32x16x105_diff,0.75)/val_regrand_grav/';
path_val_mag = '../Forward_modeling/Generate_data/data56x64_Jining_den0.6mag27(I90_D0,rand32x16x105_diff,0.75)/val_regrand_mag/';

load('../Forward_modeling/Generate_kernelmatrix/G56x64x24_grav_Jining.mat', 'G')
kernel_G = G;
load('../Forward_modeling/Generate_kernelmatrix/G56x64x24_deltaT_I90_D0_Jining.mat', 'G')
kernel_M = G;

file_path_grav = [path_val_grav, 'data', num2str(num), '.mat'];
file_path_mag = [path_val_mag, 'data', num2str(num), '.mat'];

load(file_path_grav, 'd')
d_obs_G = d;
load(file_path_mag, 'd')
d_obs_M = d;
% %%
% dg = reshape(d_obs_G,[56,64]);
% dm = reshape(d_obs_M,[56,64]);
%%
% magnetization direction
If = 90;
Df = 0;
I = 90;
D = 0;

% mesh generation
x_begin = 0;
x_end = 56*300;
y_begin = 0;
y_end = 64*300;
z_begin = 0;
z_end = 24*300;

m_a = 600;
m_b = 600;
m_c = 600;

% observed data information
dx = 300;
dy = 300;
datax_begin = 0;
datay_begin = 0;
dataz_begin = -0.1;
nx = 56;
ny = 64;
N = [ny, nx];

% Range of magnetization intensity 
mmax_G = 0.6;
mmin_G = 0;

mmax_M = 27;
mmin_M = 0;

% % Calculate kernel matrix
% [kernel_G,length_x,length_y,length_z] = Gravity_Calculate_kernel_based_on_Cuboid(x_begin,x_end,y_begin,y_end,z_begin,z_end,m_a,m_b,m_c,N,dx,dy,datax_begin,datay_begin,dataz_begin);
% [kernel_M] = Magnetic_Calculate_kernel_based_on_Cuboid(If,Df,I,D,x_begin,x_end,y_begin,y_end,z_begin,z_end,m_a,m_b,m_c,N,dx,dy,datax_begin,datay_begin,dataz_begin);
length_x = 56;
length_y = 64;
length_z = 24;
% Calculate the depth weighting matrix
C = 1;
beta1 = 2;
beta2 = 3;
temp_P1 = zeros(1,length_z);
temp_P2 = zeros(1,length_z);

for i = 1 : length_z 
    temp_P1(i) = C*(z_begin - dataz_begin + m_c / 2 + (i - 1) * m_c) ^ (-1*beta1/2);
    temp_P2(i) = C*(z_begin - dataz_begin + m_c / 2 + (i - 1) * m_c) ^ (-1*beta2/2);
end
P_G = repelem(temp_P1, length_x * length_y);
P_G = diag(P_G);
P_M = repelem(temp_P2, length_x * length_y);
P_M = diag(P_M);

%% Preoptimized conjugate gradient method
m_g=zeros(length_x* length_y* length_z,1);
m_m=zeros(length_x* length_y* length_z,1);

iter = 10;
alph_G_0 = 1e3;
alph_M_0 = 1e9;
gama_G_0 = 1;
gama_M_0 = 1;
Q = 1;

alph_G = alph_G_0;
alph_M = alph_M_0;
gama_G = gama_G_0;
gama_M = gama_M_0;

e_G = zeros(1, iter + 1);
e_M = zeros(1, iter + 1);

    % initial value
d_G = kernel_G * m_g;
delta_d_G = d_G - d_obs_G;
e_G(1) = norm(delta_d_G)/(nx*ny);

d_M = kernel_M * m_m;
delta_d_M = d_M - d_obs_M;
e_M(1) = norm(delta_d_M)/(nx*ny);

GTG = kernel_G' * kernel_G;
MTM = kernel_M' * kernel_M;
x = rand(length_x * length_y * length_z, 1);

for i  = 1 : iter
    
    A = dot(m_g, m_g);
    C = dot(m_g, m_m);
    D = dot(m_m, m_m);
    gram_G = (D * m_g - C * m_m)';
    gram_M = (A * m_m - C * m_g)';
    G = A * D - C ^ 2;
    
    if i ~= 1
        gama_G = norm(GTG*x) ^ 2 / norm(gram_G' * gram_G * x) ^ 2 * gama_G_0;
        gama_M = norm(MTM*x) ^ 2 / norm(gram_M' * gram_M * x) ^ 2 * gama_M_0;
    end

    gama_G = gama_G * Q ^ (i);
    gama_M = gama_M * Q ^ (i);
    
    b_G = -1 * kernel_G' * delta_d_G - alph_G * (P_G' * P_G) * m_g - gama_G * gram_G' * G;
 
    A_G = GTG + alph_G * (P_G' * P_G) + gama_G * (gram_G' * gram_G);
    b_M = -1 * kernel_M' * delta_d_M - alph_M * (P_M' * P_M) * m_m - gama_M * gram_M' * G;
    A_M = MTM + alph_M * (P_M' * P_M) + gama_M * (gram_M' * gram_M);
    
    delta_m_m = pcg(A_M,b_M);
    delta_m_g = pcg(A_G,b_G);
    
    m_m = m_m + delta_m_m; 
    m_g = m_g + delta_m_g;
    
    for  j = 1 : length_x* length_y* length_z
        if m_m(j) > mmax_M
            m_m(j) = mmax_M;
        elseif m_m(j) < mmin_M
            m_m(j) = mmin_M;
        end
        
        if m_g(j) > mmax_G
            m_g(j) = mmax_G;
        elseif m_g(j) < mmin_G
            m_g(j) = mmin_G;
        end
    end
    
    d_G = kernel_G * m_g;
    delta_d_G = d_G - d_obs_G;
    e_G(i + 1) = norm(delta_d_G)/(nx*ny);
    
    d_M = kernel_M * m_m;
    delta_d_M = d_M - d_obs_M;
    e_M(i + 1) = norm(delta_d_M)/(nx*ny);
    
    fprintf('iteration is %d\n', i);
    
end


% data transformation
d_pre_G = zeros(ny, nx);
d_pre_M = zeros(ny, nx);

for i = 1 : ny
for j = 1 : nx
    d_pre_G(i,j) =  d_G((i-1) * nx + j) ;
    d_pre_M(i,j) =  d_M((i-1) * nx + j) ;
end
end

m_trans_G = zeros(length_y, length_x, length_z);
m_trans_M = zeros(length_y, length_x, length_z);

for i = 1 : length_y
for j = 1 : length_x
for k = 1 : length_z
    m_trans_G(i,j,k) = m_g(length_x * length_y * (k-1) + (i-1)* length_x + j );
    m_trans_M(i,j,k) = m_m(length_x * length_y * (k-1) + (i-1)* length_x + j );
end
end
end

xx = [x_begin + m_a / 2: m_a : x_end - m_a / 2]';
yy = [y_begin + m_b / 2: m_b : y_end - m_b / 2]';
zz = [z_begin + m_c / 2: m_c : z_end - m_c / 2]';

xx = repmat(xx, length_y,1);
xx = repmat(xx, length_z,1);
yy = repelem(yy, length_x);
yy = repmat(yy, length_z,1);
zz = repelem(zz,length_x * length_y);
MPRE_G = [xx,yy,zz,m_g]; 
MPRE_M = [xx,yy,zz,m_m]; 

fprintf('********************************************************\n');
fprintf('Plot the figures, please wait \n');
fprintf('********************************************************\n');

newcolormap = colormap(jet);
d_color = mmax_M / 256;

figure(1);
for i = 1 : length_x * length_y *length_z
    if MPRE_M(i,4) > 2
        for k = 1 : 256
            value_this = k * d_color;
            if MPRE_M(i,4) < value_this
                break;
            end
        end
        plotcube([m_a,m_b,m_c],[MPRE_M(i,1)-m_a/2,MPRE_M(i,2)-m_b/2,MPRE_M(i,3)-m_c/2],0.8,newcolormap(k,:));
        hold on;
    end
end
axis([x_begin,x_end,y_begin,y_end,z_begin,z_end]);
set(gca,'XTick',x_begin:m_a * 6:x_end);
set(gca,'YTick',y_begin:m_b * 6:y_end);
set(gca,'ZTick',z_begin:m_c * 4:z_end);
set(gca,'ZDIR','reverse');
set(gca,'DataAspectRatio',[1 1 1]);
grid on;
c = colorbar;
set(get (c,'title'),'string','A/m','fontsize',12,'fontname', '����');
colormap(jet);
xlabel('Easting / m','FontSize', 12 , 'fontname', '����','fontWeight', 'bold');
ylabel('Northing / m','FontSize', 12, 'fontname', '����','fontWeight', 'bold');
zlabel('Depth / m','FontSize', 12, 'fontname', '����','fontWeight', 'bold');
set(gca, 'fontname', '����','FontSize', 8, 'LineWidth',1,'fontWeight', 'bold','TickLength', [0.008, 0.008]);
caxis([mmin_M,mmax_M]);
plotcube([400,400,400],[1000 - 200,1500 - 200,300 - 200],0,[0,0,0]);
hold on;
plotcube([400,400,400],[2000 - 200,1500 - 200,300 - 200],0,[0,0,0]);

figure(2);
pro_y = zeros(length_x, length_z);
for i = 1 : length_x
for j = 1 : length_z
    pro_y(i,j) =  m_trans_M(15,i,j);
    if pro_y(i,j) >= 0
    for k = 1 : 256
        value_this = k * d_color;
        if pro_y(i,j)< value_this
            break;
        end
    end
    x_position = (i-1) * m_a;
    z_position = (j-1) * m_c;
    rectangle('Position',[x_position,z_position,m_a,m_c],'Facecolor',newcolormap(k,:),'EdgeColor', newcolormap(k,:));
    hold on;
    end
end
end

axis([x_begin,x_end,z_begin,z_end]);
set(gca,'XTick',x_begin:4 * m_a:x_end);
set(gca,'YTick',z_begin:4 * m_c:z_end);
set(gca,'YDIR','reverse');
grid on;
colorbar;
c = colorbar;
set(get (c,'title'),'string','A/m','fontsize',12,'fontname', '����');
colormap(jet);
xlabel('Easting / m','FontSize', 12 , 'fontname', '����','fontWeight', 'bold');
ylabel('Depth / m','FontSize', 12, 'fontname', '����','fontWeight', 'bold');
set(gca,'DataAspectRatio',[1 1 1]);
colormap(newcolormap);
caxis([0,mmax_M]);   
rectangle('Position',[1000 - 200,300 - 200,400,400],'EdgeColor', [0,0,0], 'LineWidth',2);
hold on;
rectangle('Position',[2000 - 200,300 - 200,400,400],'EdgeColor', [0,0,0], 'LineWidth',2);
    
newcolormap = colormap(jet);
d_color = mmax_G / 256;

figure(3);
for i = 1 : length_x * length_y *length_z
    if MPRE_G(i,4) > 0.2
        for k = 1 : 256
            value_this = k * d_color;
            if MPRE_G(i,4) < value_this
                break;
            end
        end
        plotcube([m_a,m_b,m_c],[MPRE_G(i,1)-m_a/2,MPRE_G(i,2)-m_b/2,MPRE_G(i,3)-m_c/2],0.8,newcolormap(k,:));
        hold on;
    end
end
axis([x_begin,x_end,y_begin,y_end,z_begin,z_end]);
set(gca,'XTick',x_begin:m_a * 6:x_end);
set(gca,'YTick',y_begin:m_b * 6:y_end);
set(gca,'ZTick',z_begin:m_c * 4:z_end);
set(gca,'ZDIR','reverse');
set(gca,'DataAspectRatio',[1 1 1]);
grid on;
c = colorbar;
set(get (c,'title'),'string','g/cm^3','fontsize',12,'fontname', '����');
colormap(jet);
xlabel('Easting / m','FontSize', 12 , 'fontname', '����','fontWeight', 'bold');
ylabel('Northing / m','FontSize', 12, 'fontname', '����','fontWeight', 'bold');
zlabel('Depth / m','FontSize', 12, 'fontname', '����','fontWeight', 'bold');
set(gca, 'fontname', '����','FontSize', 8, 'LineWidth',1,'fontWeight', 'bold','TickLength', [0.008, 0.008]);
caxis([mmin_G,mmax_G]);
plotcube([400,400,400],[1000 - 200,1500 - 200,300 - 200],0,[0,0,0]);
hold on;
plotcube([400,400,400],[2000 - 200,1500 - 200,300 - 200],0,[0,0,0]);

figure(4);
pro_y = zeros(length_x, length_z);
for i = 1 : length_x
for j = 1 : length_z
    pro_y(i,j) =  m_trans_G(15,i,j);
    if pro_y(i,j) >= 0
    for k = 1 : 256
        value_this = k * d_color;
        if pro_y(i,j)< value_this
            break;
        end
    end
    x_position = (i-1) * m_a;
    z_position = (j-1) * m_c;
    rectangle('Position',[x_position,z_position,m_a,m_c],'Facecolor',newcolormap(k,:),'EdgeColor', newcolormap(k,:));
    hold on;
    end
end
end

axis([x_begin,x_end,z_begin,z_end]);
set(gca,'XTick',x_begin:4 * m_a:x_end);
set(gca,'YTick',z_begin:4 * m_c:z_end);
set(gca,'YDIR','reverse');
grid on;
colorbar;
c = colorbar;
set(get (c,'title'),'string','g/cm^3','fontsize',12,'fontname', '����');
colormap(jet);
xlabel('Easting / m','FontSize', 12 , 'fontname', '����','fontWeight', 'bold');
ylabel('Depth / m','FontSize', 12, 'fontname', '����','fontWeight', 'bold');
set(gca,'DataAspectRatio',[1 1 1]);
colormap(newcolormap);
caxis([0,mmax_G]);   
rectangle('Position',[1000 - 200,300 - 200,400,400],'EdgeColor', [0,0,0], 'LineWidth',2);
hold on;
rectangle('Position',[2000 - 200,300 - 200,400,400],'EdgeColor', [0,0,0], 'LineWidth',2);
    
    
    
   


