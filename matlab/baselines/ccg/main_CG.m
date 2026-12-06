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

% Program begin
clc;
clear;
%%
% Reading model Data
file_path_grav = ['RW_Combination_Grav', '.mat'];
file_path_mag = ['RW_Combination_Mag','.mat'];

load(file_path_grav, 'd')
d_obs_G = d;
d_obs_G = d_obs_G';
d_obs_G = reshape(d_obs_G,[size(d,1) * size(d,2), 1]);

load(file_path_mag, 'd')
d_obs_M = d;
d_obs_M = d_obs_M';
d_obs_M = reshape(d_obs_M,[size(d,1) * size(d,2), 1]);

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
% �˾�������ߴ�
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
mmax_G = 0.8;
mmin_G = 0;

mmax_M = 39;
mmin_M = 0;
%%
% % Calculate kernel matrix
fprintf('���������˾���\n');
[kernel_G,length_x,length_y,length_z] = Gravity_Calculate_kernel_based_on_Cuboid(x_begin,x_end,y_begin,y_end,z_begin,z_end,m_a,m_b,m_c,N,dx,dy,datax_begin,datay_begin,dataz_begin);
fprintf('��������˾���\n');
[kernel_M] = Magnetic_Calculate_kernel_based_on_Cuboid(If,Df,I,D,x_begin,x_end,y_begin,y_end,z_begin,z_end,m_a,m_b,m_c,N,dx,dy,datax_begin,datay_begin,dataz_begin);
%%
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
%%
tic
% Preoptimized conjugate gradient method
m_g=zeros(length_x* length_y* length_z,1);
m_m=zeros(length_x* length_y* length_z,1);


k_G = kernel_G * P_G ^ (-1);
k_M = kernel_M * P_M ^ (-1);

% % ����P_G��P_M�ĶԽ�Ԫ�ص���
% w_G = repelem(temp_P1, length_x * length_y);
% w_M = repelem(temp_P2, length_x * length_y);
% w_G_inv = 1.0 ./ w_G;
% w_M_inv = 1.0 ./ w_M;
% 
% % ���г��ԶԽǵ�������Ч�ҽ�ʡ�ڴ棩
% kernel_G = kernel_G * diag(w_G_inv);
% kernel_M = kernel_M * diag(w_M_inv);

GTG = k_G' * k_G;
MTM = k_M' * k_M;

% iter = 40;
% beta_G0 = 0.7;
% beta_M0 = 0.7;
% lamuda_G0 = 0.5;
% lamuda_M0 = 4;
% beta_G = beta_G0;
% beta_M = beta_M0;
% lamuda_G = lamuda_G0;
% lamuda_M = lamuda_M0;
% Q = 0.95; 
% % ��1200���Ǻý��
% iter = 5;
% % ���ƽ����ݶ���Ȩ��
% beta_G0 = 1;
% beta_M0 = 30;
% % �������������Ȩ��
% lamuda_G0 = 0.1;
% lamuda_M0 = 3;
% % ˥������
% Q = 0.9; 

iter = 50;
% ���ƽ����ݶ���Ȩ��
beta_G0 = 1;
beta_M0 = 0.45;
% �������������Ȩ��
lamuda_G0 = 0.7;
lamuda_M0 = 1.3;
% ˥������
Q = 0.8; 

beta_G = beta_G0;
beta_M = beta_M0;
lamuda_G = lamuda_G0;
lamuda_M = lamuda_M0;


allowable_error = 0.000001;
e_G = zeros(1, iter + 1);
e_M = zeros(1, iter + 1);

    % initial value
d_G = k_G * m_g;
delta_d_G = d_obs_G - d_G;
e_G(1) = norm(delta_d_G)/(nx*ny);

d_M = k_M * m_m;
delta_d_M = d_obs_M - d_M;
e_M(1) = norm(delta_d_M)/(nx*ny);

m_g_temp = zeros(length_x * length_y * length_z,1);
m_m_temp = zeros(length_x * length_y * length_z,1);

E = eye(length_x * length_y * length_z);
[Dx, Dy, Dz] = TV_grad(length_x,length_y,length_z);
Dxyz = Dx' * Dx + Dy' * Dy + Dz' * Dz;

for i  = 1 : iter
    
    
    [tao_xg, tao_yg, tao_zg] = Cross_gradient(m_g,m_m,length_x,length_y,length_z,m_a,m_b,m_c);
    [Bgx,Bgy,Bgz] = Grad_Bg(m_m,length_x,length_y,length_z,m_a,m_b,m_c);
    [Bmx,Bmy,Bmz] = Grad_Bm(m_g,length_x,length_y,length_z,m_a,m_b,m_c);
    Bmx = - Bmx; 
    Bmy = - Bmy;
    Bmz = - Bmz;
    tao_xm = -tao_xg;
    tao_ym = -tao_yg;
    tao_zm = -tao_zg;
    
    if i ~= 1
    beta_G =  beta_G0 * (delta_d_G' * delta_d_G) / (tao_xg' * tao_xg + tao_yg' * tao_yg + tao_zg' * tao_zg);
    beta_M =  beta_M0 * (delta_d_M' * delta_d_M) / (tao_xm' * tao_xm + tao_ym' * tao_ym + tao_zm' * tao_zm);
    
    lamuda_G = lamuda_G0 * sum(abs(diag(GTG))) / sum(abs(diag(Dxyz)));
    lamuda_M = lamuda_M0 * sum(abs(diag(MTM))) / sum(abs(diag(Dxyz)));
    
%     lamuda_G = lamuda_G0 * sum(abs(diag(GTG))) / sum(abs(diag(E)));
%     lamuda_M = lamuda_M0 * sum(abs(diag(MTM))) / sum(abs(diag(E)));

    end
    beta_G = beta_G * Q ^ i;
    beta_M = beta_M * Q ^ i;
    
    % form : Am = b
    b_G = k_G' * delta_d_G - beta_G * (Bgx' * tao_xg + Bgy' * tao_yg + Bgz' * tao_zg);
    A_G = GTG + beta_G * (Bgx' * Bgx + Bgy' * Bgy + Bgz' * Bgz ) + lamuda_G * (Dxyz);
    
    b_M = k_M' * delta_d_M - beta_M * (Bmx' * tao_xm + Bmy' * tao_ym + Bmz' * tao_zm);
    A_M = MTM + beta_M * (Bmx' * Bmx + Bmy' * Bmy + Bmz' * Bmz ) + lamuda_M * (Dxyz);
    
%     b_G = kernel_G' * delta_d_G;
%     A_G = GTG;
%     
%     b_M = kernel_M' * delta_d_M;
%     A_M = MTM;
    
%     A_G = P_G * A_G;
%     A_M = P_M * A_M;
%     
%     b_G = P_G * b_G;
%     b_M = P_M * b_M;
%     
    
    % Use conjugate gradient to calculate delta_m
%     delta_m_G = CG(A_G,b_G);
%     delta_m_M = CG(A_M,b_M);
    
    delta_m_G = pcg(A_G,b_G,0.001);
    delta_m_M = pcg(A_M,b_M,0.001);

%       m_g = pcg(A_G,b_G,0.001);
%       m_m = pcg(A_M,b_M,0.001);
%       
    % updata m
    m_g = m_g +  delta_m_G;
    m_m = m_m +  delta_m_M;
    
    m_g_temp = P_G ^ (-1) * m_g;
    m_m_temp = P_M ^ (-1) * m_m;
    
    for  j = 1 : length_x* length_y* length_z
        if m_m_temp(j) > mmax_M
            m_m_temp(j) = mmax_M;
        elseif m_m_temp(j) < mmin_M
            m_m_temp(j) = mmin_M;
        end
        
        if m_g_temp(j) > mmax_G
            m_g_temp(j) = mmax_G;
        elseif m_g_temp(j) < mmin_G
            m_g_temp(j) = mmin_G;
        end
    end
    
    m_g = P_G * m_g_temp;
    m_m = P_M * m_m_temp;
    
    d_G = k_G * m_g;
    delta_d_G = d_obs_G - d_G;
    e_G(i + 1) = norm(delta_d_G)/(nx*ny);
    
    d_M = k_M * m_m;
    delta_d_M = d_obs_M - d_M;
    e_M(i + 1) = norm(delta_d_M)/(nx*ny);
    
    fprintf('iteration is %d\n', i);
    
    if e_M(i + 1) < allowable_error || e_G(i + 1) < allowable_error
        break;
    end
    fprintf('iteration is %d\n', i);
    fprintf('����%d��������������ϲ�=%.4f\n', i, e_G(i+1));
    fprintf('����%d������������ϲ�=%.4f\n', i, e_M(i+1));
end

m_g = P_G ^ (-1) * m_g;
m_m = P_M ^ (-1) * m_m;

toc

save('Gramian_RW_Combination_pre_m_grav','m_g')
save('Gramian_RW_Combination_pre_m_mag','m_m')

file_path_grav = ['Gramian_RW_Combination_pre_m_grav', '.mat'];
file_path_mag = ['Gramian_RW_Combination_pre_m_mag', '.mat'];

load(file_path_grav, 'm_g')
load(file_path_mag, 'm_m')

%%
% ��������Ϊ��ά����
% m_g = reshape(m_g, [42, 48, 18]);
% m_m = reshape(m_m, [42, 48, 18]);
m_g = reshape(m_g, [28, 32, 12]);
m_m = reshape(m_m, [28, 32, 12]);
% ��������ģ�͵���������
[x,y,z] = meshgrid(1:size(m_g,2), 1:size(m_g,1), 1:size(m_g,3));

% �������ģ�͵���������
new_size = [56, 64, 24];
[xi,yi,zi] = meshgrid(linspace(1, size(m_g,2), new_size(2)),...
                      linspace(1, size(m_g,1), new_size(1)),...
                      linspace(1, size(m_g,3), new_size(3)));

% ������ά��ֵ
m_g = interp3(x, y, z, m_g, xi, yi, zi);
m_m = interp3(x, y, z, m_m, xi, yi, zi);

% ��ʾ��ֵǰ��ĳߴ�
% fprintf('m_gԭʼģ�ͳߴ�: (%d, %d, %d)\n', size(m_g));
fprintf('m_g��ֵ��ģ�ͳߴ�: (%d, %d, %d)\n', size(m_g));    

save(['Gramian_RW_Combination_interp3_pre_m_grav', '.mat'],'m_g')
save(['Gramian_RW_Combination_interp3_pre_m_mag', '.mat'],'m_m')
%%
% magnetization direction
If = 90;
Df = 0;
I = 90;
D = 0;

% mesh generation
x_begin1 = 0;
x_end1 = 56*300;
y_begin1 = 0;
y_end1 = 64*300;
z_begin1 = 0;
z_end1 = 24*300;
% �˾�������ߴ�
m_a1 = 300;
m_b1 = 300;
m_c1 = 300;
% observed data information
dx1 = 300;
dy1 = 300;
datax_begin1 = 0;
datay_begin1 = 0;
dataz_begin1 = -0.1;
nx1 = 56;
ny1 = 64;
N1 = [ny1, nx1];
% % Calculate kernel matrix
fprintf('���������˾���\n');
[kernel_G1,length_x1,length_y1,length_z1] = Gravity_Calculate_kernel_based_on_Cuboid(x_begin1,x_end1,y_begin1,y_end1,z_begin1,z_end1,m_a1,m_b1,m_c1,N1,dx1,dy1,datax_begin1,datay_begin1,dataz_begin1);
fprintf('��������˾���\n');
[kernel_M1] = Magnetic_Calculate_kernel_based_on_Cuboid(If,Df,I,D,x_begin1,x_end1,y_begin1,y_end1,z_begin1,z_end1,m_a1,m_b1,m_c1,N1,dx1,dy1,datax_begin1,datay_begin1,dataz_begin1);
%%
% d_obs_G = reshape(d_obs_G, nx*ny,1);
m_g = reshape(m_g, length_x1*length_y1*length_z1,1);
d_G1 = kernel_G1 * m_g;
delta_d_G = d_G1 - d_obs_G;
% delta_d_G = reshape(delta_d_G, nx, ny);

m_m = reshape(m_m, length_x1*length_y1*length_z1,1);
d_M1 = kernel_M1 * m_m;
delta_d_M = d_M1 - d_obs_M;
% delta_d_M = reshape(delta_d_M, nx, ny);
save(['Gramian_RW_Combination_res_d_grav', '.mat'],'delta_d_G')
save(['Gramian_RW_Combination_res_d_mag', '.mat'],'delta_d_M')
%%
% % data transformation
% d_pre_G = zeros(ny, nx);
% d_pre_M = zeros(ny, nx);
% 
% for i = 1 : ny
% for j = 1 : nx
%     d_pre_G(i,j) =  d_G((i-1) * nx + j) ;
%     d_pre_M(i,j) =  d_M((i-1) * nx + j) ;
% end
% end
% 
% m_trans_G = zeros(length_y, length_x, length_z);
% m_trans_M = zeros(length_y, length_x, length_z);
% 
% for i = 1 : length_y
% for j = 1 : length_x
% for k = 1 : length_z
%     m_trans_G(i,j,k) = m_g(length_x * length_y * (k-1) + (i-1)* length_x + j );
%     m_trans_M(i,j,k) = m_m(length_x * length_y * (k-1) + (i-1)* length_x + j );
% end
% end
% end
% %%
% xx = [x_begin + m_a / 2: m_a : x_end - m_a / 2]';
% yy = [y_begin + m_b / 2: m_b : y_end - m_b / 2]';
% zz = [z_begin + m_c / 2: m_c : z_end - m_c / 2]';
% 
% xx = repmat(xx, length_y,1);
% xx = repmat(xx, length_z,1);
% yy = repelem(yy, length_x);
% yy = repmat(yy, length_z,1);
% zz = repelem(zz,length_x * length_y);
% MPRE_G = [xx,yy,zz,m_g]; 
% MPRE_M = [xx,yy,zz,m_m]; 
% %%
% fprintf('********************************************************\n');
% fprintf('Plot the figures, please wait \n');
% fprintf('********************************************************\n');
% 
% newcolormap = colormap(jet);
% d_color = mmax_M / 256;
% 
% figure(1);
% for i = 1 : length_x * length_y *length_z
%     if MPRE_M(i,4) > 10
%         for k = 1 : 256
%             value_this = k * d_color;
%             if MPRE_M(i,4) < value_this
%                 break;
%             end
%         end
%         plotcube([m_a,m_b,m_c],[MPRE_M(i,1)-m_a/2,MPRE_M(i,2)-m_b/2,MPRE_M(i,3)-m_c/2],0.8,newcolormap(k,:));
%         hold on;
%     end
% end
% axis([x_begin,x_end,y_begin,y_end,z_begin,z_end]);
% set(gca,'XTick',x_begin:m_a * 6:x_end);
% set(gca,'YTick',y_begin:m_b * 6:y_end);
% set(gca,'ZTick',z_begin:m_c * 4:z_end);
% set(gca,'ZDIR','reverse');
% set(gca,'DataAspectRatio',[1 1 1]);
% grid on;
% c = colorbar;
% set(get (c,'title'),'string','A/m','fontsize',12,'fontname', '����');
% colormap(jet);
% xlabel('Easting / m','FontSize', 12 , 'fontname', '����','fontWeight', 'bold');
% ylabel('Northing / m','FontSize', 12, 'fontname', '����','fontWeight', 'bold');
% zlabel('Depth / m','FontSize', 12, 'fontname', '����','fontWeight', 'bold');
% set(gca, 'fontname', '����','FontSize', 8, 'LineWidth',1,'fontWeight', 'bold','TickLength', [0.008, 0.008]);
% caxis([mmin_M,mmax_M]);
% plotcube([400,400,400],[1000 - 200,1500 - 200,300 - 200],0,[0,0,0]);
% hold on;
% plotcube([400,400,400],[2000 - 200,1500 - 200,300 - 200],0,[0,0,0]);
% %%    
% newcolormap = colormap(jet);
% d_color = mmax_G / 256;
% 
% figure(2);
% for i = 1 : length_x * length_y *length_z
%     if MPRE_G(i,4) > 0.2
%         for k = 1 : 256
%             value_this = k * d_color;
%             if MPRE_G(i,4) < value_this
%                 break;
%             end
%         end
%         plotcube([m_a,m_b,m_c],[MPRE_G(i,1)-m_a/2,MPRE_G(i,2)-m_b/2,MPRE_G(i,3)-m_c/2],0.8,newcolormap(k,:));
%         hold on;
%     end
% end
% axis([x_begin,x_end,y_begin,y_end,z_begin,z_end]);
% set(gca,'XTick',x_begin:m_a * 6:x_end);
% set(gca,'YTick',y_begin:m_b * 6:y_end);
% set(gca,'ZTick',z_begin:m_c * 4:z_end);
% set(gca,'ZDIR','reverse');
% set(gca,'DataAspectRatio',[1 1 1]);
% grid on;
% c = colorbar;
% set(get (c,'title'),'string','g/cm^3','fontsize',12,'fontname', '����');
% colormap(jet);
% xlabel('Easting / m','FontSize', 12 , 'fontname', '����','fontWeight', 'bold');
% ylabel('Northing / m','FontSize', 12, 'fontname', '����','fontWeight', 'bold');
% zlabel('Depth / m','FontSize', 12, 'fontname', '����','fontWeight', 'bold');
% set(gca, 'fontname', '����','FontSize', 8, 'LineWidth',1,'fontWeight', 'bold','TickLength', [0.008, 0.008]);
% caxis([mmin_G,mmax_G]);
% plotcube([400,400,400],[1000 - 200,1500 - 200,300 - 200],0,[0,0,0]);
% hold on;
% plotcube([400,400,400],[2000 - 200,1500 - 200,300 - 200],0,[0,0,0]);
% 
% % newcolormap = colormap(jet);
% % 
% % figure(1)
% % subplot(4,1,1)
% % d_color = 1 / 256;
% % for i = 1 : length_x * length_y *length_z
% %     if MPRE_G(i,4) > 0.3
% %         for k = 1 : 256
% %             value_this = k * d_color;
% %             if MPRE_G(i,4) < value_this
% %                 break;
% %             end
% %         end
% % %         plotcube([m_a,m_b,m_c],[MPRE_G(i,1)-m_a/2,MPRE_G(i,2)-m_b/2,MPRE_G(i,3)-m_c/2],0.8,newcolormap(k,:));
% %         hold on;
% %     end
% % end
% % axis([x_begin,x_end,y_begin,y_end,z_begin,z_end]);
% % set(gca,'XTick',x_begin:m_a:x_end);
% % set(gca,'YTick',y_begin:m_b:y_end);
% % set(gca,'ZTick',z_begin:m_c:z_end);
% % set(gca,'ZDIR','reverse');
% % grid on;
% % colorbar;
% % colormap(jet);
% % caxis([0,1]);
% % 
% % subplot(4,1,2)
% % pro_x = zeros(length_y, length_z);
% % for i = 1 : length_y
% % for j = 1 : length_z
% %     pro_x(i,j) =  m_trans_G(i,5,j);
% %     if pro_x(i,j) >= 0
% %     for k = 1 : 256
% %         value_this = k * d_color;
% %         if pro_x(i,j)< value_this
% %             break;
% %         end
% %     end
% %     y_position = (i-1) * m_b;
% %     z_position = (j-1) * m_c;
% %     rectangle('Position',[y_position,z_position,m_b,m_c],'Facecolor',newcolormap(k,:));
% %     hold on;
% %     end
% % end
% % end
% % 
% % axis([y_begin,y_end,z_begin,z_end]);
% % set(gca,'XTick',y_begin:m_b:y_end);
% % set(gca,'YTick',z_begin:m_c:z_end);
% % set(gca,'YDIR','reverse');
% % grid on;
% % colorbar;
% % colormap(newcolormap);
% % caxis([0,1]);
% % 
% % subplot(4,1,3)
% % pro_y = zeros(length_x, length_z);
% % for i = 1 : length_x
% % for j = 1 : length_z
% %     pro_y(i,j) =  m_trans_G(5,i,j);
% %     if pro_y(i,j) >= 0
% %     for k = 1 : 256
% %         value_this = k * d_color;
% %         if pro_y(i,j)< value_this
% %             break;
% %         end
% %     end
% %     x_position = (i-1) * m_a;
% %     z_position = (j-1) * m_c;
% %     rectangle('Position',[x_position,z_position,m_a,m_c],'Facecolor',newcolormap(k,:));
% %     hold on;
% %     end
% % end
% % end
% % 
% % axis([x_begin,x_end,z_begin,z_end]);
% % set(gca,'XTick',x_begin:m_a:x_end);
% % set(gca,'YTick',z_begin:m_c:z_end);
% % set(gca,'YDIR','reverse');
% % grid on;
% % colorbar;
% % colormap(newcolormap);
% % caxis([0,1]);
% % 
% % subplot(4,1,4)
% % pro_z = zeros(length_y, length_x);
% % for i = 1 : length_y
% % for j = 1 : length_x
% %     pro_z(i,j) =  m_trans_G(i,j,4);
% %     if pro_z(i,j) >= 0
% %     for k = 1 : 256
% %         value_this = k * d_color;
% %         if pro_z(i,j)< value_this
% %             break;
% %         end
% %     end
% %     y_position = (i-1) * m_b;
% %     x_position = (j-1) * m_a;
% %     rectangle('Position',[x_position,y_position,m_a,m_b],'Facecolor',newcolormap(k,:));
% %     hold on;
% %     end
% % end
% % end
% % 
% % axis([x_begin,x_end,y_begin,y_end]);
% % set(gca,'XTick',x_begin:m_a:x_end);
% % set(gca,'YTick',y_begin:m_b:y_end);
% % grid on;
% % colorbar;
% % colormap(newcolormap);
% % caxis([0,1]);
% % %%   
% % figure(2)
% % subplot(4,1,1)
% % d_color = 10 / 256;
% % for i = 1 : length_x * length_y *length_z
% %     if MPRE_M(i,4) > 3
% %         for k = 1 : 256
% %             value_this = k * d_color;
% %             if MPRE_M(i,4) < value_this
% %                 break;
% %             end
% %         end
% %         plotcube([m_a,m_b,m_c],[MPRE_M(i,1)-m_a/2,MPRE_M(i,2)-m_b/2,MPRE_M(i,3)-m_c/2],0.8,newcolormap(k,:));
% %         hold on;
% %     end
% % end
% % axis([x_begin,x_end,y_begin,y_end,z_begin,z_end]);
% % set(gca,'XTick',x_begin:m_a:x_end);
% % set(gca,'YTick',y_begin:m_b:y_end);
% % set(gca,'ZTick',z_begin:m_c:z_end);
% % set(gca,'ZDIR','reverse');
% % grid on;
% % colorbar;
% % colormap(jet);
% % caxis([0,10]);
% % 
% % %%
% % subplot(4,1,2)
% % pro_x = zeros(length_y, length_z);
% % for i = 1 : length_y
% % for j = 1 : length_z
% %     pro_x(i,j) =  m_trans_M(i,5,j);
% %     if pro_x(i,j) >= 0
% %     for k = 1 : 256
% %         value_this = k * d_color;
% %         if pro_x(i,j)< value_this
% %             break;
% %         end
% %     end
% %     y_position = (i-1) * m_b;
% %     z_position = (j-1) * m_c;
% %     rectangle('Position',[y_position,z_position,m_b,m_c],'Facecolor',newcolormap(k,:));
% %     hold on;
% %     end
% % end
% % end
% % 
% % axis([y_begin,y_end,z_begin,z_end]);
% % set(gca,'XTick',y_begin:m_b:y_end);
% % set(gca,'YTick',z_begin:m_c:z_end);
% % set(gca,'YDIR','reverse');
% % grid on;
% % colorbar;
% % colormap(newcolormap);
% % caxis([0,10]);
% % %%
% % subplot(4,1,3)
% % pro_y = zeros(length_x, length_z);
% % for i = 1 : length_x
% % for j = 1 : length_z
% %     pro_y(i,j) =  m_trans_M(5,i,j);
% %     if pro_y(i,j) >= 0
% %     for k = 1 : 256
% %         value_this = k * d_color;
% %         if pro_y(i,j)< value_this
% %             break;
% %         end
% %     end
% %     x_position = (i-1) * m_a;
% %     z_position = (j-1) * m_c;
% %     rectangle('Position',[x_position,z_position,m_a,m_c],'Facecolor',newcolormap(k,:));
% %     hold on;
% %     end
% % end
% % end
% % 
% % axis([x_begin,x_end,z_begin,z_end]);
% % set(gca,'XTick',x_begin:m_a:x_end);
% % set(gca,'YTick',z_begin:m_c:z_end);
% % set(gca,'YDIR','reverse');
% % grid on;
% % colorbar;
% % colormap(newcolormap);
% % caxis([0,10]);
% % 
% % %%
% % subplot(4,1,4)
% % pro_z = zeros(length_y, length_x);
% % for i = 1 : length_y
% % for j = 1 : length_x
% %     pro_z(i,j) =  m_trans_M(i,j,4);
% %     if pro_z(i,j) >= 0
% %     for k = 1 : 256
% %         value_this = k * d_color;
% %         if pro_z(i,j)< value_this
% %             break;
% %         end
% %     end
% %     y_position = (i-1) * m_b;
% %     x_position = (j-1) * m_a;
% %     rectangle('Position',[x_position,y_position,m_a,m_b],'Facecolor',newcolormap(k,:));
% %     hold on;
% %     end
% % end
% % end
% % 
% % axis([x_begin,x_end,y_begin,y_end]);
% % set(gca,'XTick',x_begin:m_a:x_end);
% % set(gca,'YTick',y_begin:m_b:y_end);
% % grid on;
% % colorbar;
% % colormap(newcolormap);
% % caxis([0,10]);
% %     
% %     
% %     
% %    
% % 
% % 
