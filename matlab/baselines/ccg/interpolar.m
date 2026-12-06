clc;
clear;

% Reading model Data
% % diff
% g_num = 3300;
% m_num = 1300;
% % partial homology
% g_num = 2900;
% m_num = 2000;
% homology
g_num = 5000;
m_num = 5000;

path_val_grav = 'D:\Softwares\1_Python\pythonProject\DL_Inversion\Inversion\cross_gradient\';
path_val_mag = 'D:\Softwares\1_Python\pythonProject\DL_Inversion\Inversion\cross_gradient\';

% file_path_grav = [path_val_grav, num2str(g_num), 'm_g.mat'];
% file_path_mag = [path_val_mag, num2str(m_num), 'm_m.mat'];

file_path_grav = [path_val_grav, 'Jining_m_g2.mat'];
file_path_mag = [path_val_mag,  'Jining_m_m2.mat'];

load(file_path_grav, 'm_g')
load(file_path_mag, 'm_m')


% ��������Ϊ��ά����
m_g = reshape(m_g, [42, 48, 18]);
m_m = reshape(m_m, [42, 48, 18]);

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

save([num2str(g_num), 'm_g_interp3.mat'],'m_g')
save([num2str(m_num), 'm_m_interp3.mat'],'m_m')

% save('Jining_m_g2_interp3.mat','m_g')
% save('Jining_m_m2_interp3.mat','m_m')