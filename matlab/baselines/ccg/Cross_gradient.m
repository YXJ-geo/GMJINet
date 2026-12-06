function [tao_x, tao_y, tao_z] = Cross_gradient(m1,m2,length_x,length_y,length_z,m_a,m_b,m_c)

m1_temp = zeros(length_y, length_x, length_z);
m2_temp = zeros(length_y, length_x, length_z);
tao_x = zeros(length_x*length_y*length_z,1);
tao_y = zeros(length_x*length_y*length_z,1);
tao_z = zeros(length_x*length_y*length_z,1);

for i = 1 : length_y
for j = 1 : length_x
for k = 1 : length_z
    
    m1_temp(i, j, k) = m1(length_x * length_y *(k-1) + length_x * (i - 1) + j);
    m2_temp(i, j, k) = m2(length_x * length_y *(k-1) + length_x * (i - 1) + j);
    
end
end
end

for i = 1 : length_x*length_y*length_z 
        
    depth = floor((i - 1) / (length_x * length_y)) + 1;
    temp = mod(i - 1, length_x * length_y) + 1;
    row = floor((temp - 1)/length_x) + 1;
    line = mod(temp - 1, length_x) + 1;
    
    if row ~= 1 && line ~= 1 && depth ~= 1 && row ~= length_y && line ~= length_x && depth ~= length_z
        
    tao_x(i) =   (m1_temp(row + 1, line, depth) - m1_temp(row - 1, line, depth)) / (2 * m_b) * ...
                 (m2_temp(row, line, depth + 1) - m2_temp(row, line, depth - 1)) / (2 * m_c) - ...
                 (m1_temp(row, line, depth + 1) - m1_temp(row, line, depth - 1)) / (2 * m_c) * ...
                 (m2_temp(row + 1, line, depth) - m2_temp(row - 1, line, depth)) / (2 * m_b);
                 
    tao_y(i) =   (m1_temp(row, line, depth + 1) - m1_temp(row, line, depth - 1)) / (2 * m_c) * ...
                 (m2_temp(row, line + 1, depth) - m2_temp(row, line - 1, depth)) / (2 * m_a) - ...
                 (m1_temp(row, line + 1, depth) - m1_temp(row, line - 1, depth)) / (2 * m_a) * ...
                 (m2_temp(row, line, depth + 1) - m2_temp(row, line, depth - 1)) / (2 * m_c);
                 
    tao_z(i) =   (m1_temp(row, line + 1, depth) - m1_temp(row, line - 1, depth)) / (2 * m_a) * ...
                 (m2_temp(row + 1, line, depth) - m2_temp(row - 1, line, depth)) / (2 * m_b) - ...
                 (m1_temp(row + 1, line, depth) - m1_temp(row - 1, line, depth)) / (2 * m_b) * ...
                 (m2_temp(row, line + 1, depth) - m2_temp(row, line - 1, depth)) / (2 * m_a);
             
    else
        
    tao_x(i) = 0;
    tao_y(i) = 0;
    tao_z(i) = 0;
    
    end
    
    tao(i) =  (tao_x(i) ^ 2 + tao_y(i) ^ 2 + tao_z(i) ^ 2) ^ (1/2);
        
    
end

end