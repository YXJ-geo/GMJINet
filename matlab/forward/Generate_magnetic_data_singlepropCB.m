clc;
clear;
close all;
%% �������ã���z_type����Ȳ㣬ÿ����Ȳ���rand_type_perlayer�����ͬԴģ�ͺ�rand_type_part_perlayer�ֲ���ͬԴģ�ͣ���rand_type + rand_type_part������������ÿ����������7 * 15��ѵ��������
z_type = 16;
rand_type_perlayer = 160;
rand_type_part_perlayer = 0;
rand_type = rand_type_perlayer * z_type; % 384
rand_type_part = rand_type_part_perlayer * z_type; % 128
reg_type = 0;
reg_type_part = 0;
num_tra_pertype = 7;
num_val_pertype = 3;
num_tra_part_pertype = 0;
num_val_part_pertype = 0;

num_tra_randreg = num_tra_pertype * rand_type;
num_val_randreg = num_val_pertype * rand_type;
num_tra_partall = num_tra_part_pertype * rand_type_part;
num_val_partall = num_val_part_pertype * rand_type_part;

nsx = 56;
nsy = 64;
nbz = 24;
pad = 3;

% The magnetic sources have a magnetization contrast of 1 A/m against a homogeneous background of 0 A/m.
% %�Ż��ʣ�k(��ԴŻ���)
% k = 1/50000;
% %�Ż���ǿ��Mi��Ĭ��Ϊ�شų�ǿ��T��nT��
% Mi = -50000;
% ��������ѧ��ʽB=?0*H,�����ڵ����õĸ�Ӧ�Ż�ǿ��B=53800nT����ô���ݹ�ʽH=53800[nT]/(4*pi*10-7[T*m/A])=42.83[A/m]
%�Ż�ǿ��M��A/m��(�涨Z������Ϊ������)
M = -1;

path_tra_m_partial = '../Generate_model/model(56x64x24,rand)/mutibody/tra_part2/';
path_val_m_partial = '../Generate_model/model(56x64x24,rand)/mutibody/val_part2/';

path_tra_d_partial = './data56x64_Jining_multibodyCB_singleprop/tra_part_mag/';
path_val_d_partial = './data56x64_Jining_multibodyCB_singleprop/val_part_mag/';

load('./G56x64x24_deltaT_I90_D0_Jining.mat', 'G')

%% ���ݼ��㣨random��regular��
tic
for num = 0: num_tra_randreg-1
    file=[path_tra_m_partial, 'model', num2str(num), '.dat'];
    savefile = [path_tra_d_partial, 'data', num2str(num), '.mat'];
    input = load(file);
    [modeling_m,modeling_n] = size(input);
    m = zeros(nsx * nsy * nbz,1);
    for i = 1:modeling_m
        m(input(i,1) + nsx * (input(i,2) - 1) + nsx * nsy * (input(i,3) - 1)) = input(i,4) * M;
                % ֻҪԭģ�ͷ�0���͸�ֵΪ0.6�����򱣳�0����m�ѳ�ʼ��Ϊ0����else��ʡ�ԣ�
        if input(i,4) ~= 0
            m(input(i,1) + nsx * (input(i,2) - 1) + nsx * nsy * (input(i,3) - 1)) = -27; 
        end
    end
    d = G * m;
    m = abs(m);
    save(savefile, 'd', 'm');
end
for num = 0: num_val_randreg-1
    file=[path_val_m_partial, 'model', num2str(num), '.dat'];
    savefile = [path_val_d_partial, 'data', num2str(num), '.mat'];
    input = load(file);
    [modeling_m,modeling_n] = size(input);
    m = zeros(nsx * nsy * nbz,1);
    for i = 1:modeling_m
        m(input(i,1) + nsx * (input(i,2) - 1) + nsx * nsy * (input(i,3) - 1)) = input(i,4) * M;
                % ֻҪԭģ�ͷ�0���͸�ֵΪ0.6�����򱣳�0����m�ѳ�ʼ��Ϊ0����else��ʡ�ԣ�
        if input(i,4) ~= 0
            m(input(i,1) + nsx * (input(i,2) - 1) + nsx * nsy * (input(i,3) - 1)) = -27; 
        end
    end
    d = G * m;
    m = abs(m);
    save(savefile, 'd', 'm');
end

toc
%% parsave����
function parsave (savefile,varargin)
% parsave v1.0.0 (June 2016).
% parsave allows to save variables to a .mat-file while in a parfor loop.
% This is not possible using the regular 'save' command.
%
% SYNTAX:   parsave(FileName,Variable1,Variable2,...)
%
% NOTE: Unlike 'save', do NOT pass the variable names to this function
% (e.g. 'Variable') but instead the variable itself, so without using the
% quotes. An example of correct usage is:
% CORRECT: parsave('file.mat',x,y,z);
%
% This would be INCORRECT: parsave('file.mat','x','y','z'); %Incorrect!
%
%Copyright (c) 2016 Joost H. Weijs
%ENS Lyon, France
%<jhweijs@gmail.com>
for i=1:nargin-1
    %Get name of variable
    name{i}=inputname(i+1);
     %Create variable in function scope
    eval([name{i} '=varargin{' num2str(i) '};']); 
end
%Save all the variables, do this by constructing the appropriate command
%and then use eval to run it.
comstring=['save(''' savefile ''''];
for i=1:nargin-1
    comstring=[comstring ',''' name{i} ''''];
end
comstring=[comstring ');'];
eval(comstring);
end
% function [] = parsave(savefile,d,m)
% %save x,y in dir
% % so I can save in parfor loop
% save(savefile,'d','m');
% end
