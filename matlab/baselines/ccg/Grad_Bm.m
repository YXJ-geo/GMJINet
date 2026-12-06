function [Bmx,Bmy,Bmz] = Grad_Bm(m_g,length_x,length_y,length_z,m_a,m_b,m_c)

Bmx = zeros(length_x*length_y*length_z, length_x*length_y*length_z);
Bmy = zeros(length_x*length_y*length_z, length_x*length_y*length_z);
Bmz = zeros(length_x*length_y*length_z, length_x*length_y*length_z);

for i = 1 : length_x*length_y*length_z
    
    depth = floor((i - 1) / (length_x * length_y)) + 1;
    temp = mod(i - 1, length_x * length_y) + 1;
    row = floor((temp - 1)/length_x) + 1;
    line = mod(temp - 1, length_x) + 1;
    
    if row ~= 1 && line ~= 1 && depth ~= 1 && row ~= length_y && line ~= length_x && depth ~= length_z
        
    Bmx(i,i-length_x) = -1 / (2 * m_b) * (m_g(i+length_x*length_y) -  m_g(i-length_x*length_y)) / (2 * m_c);
    Bmx(i,i+length_x) = -1 * Bmx(i,i-length_x);
    Bmx(i,i-length_x*length_y) = 1 / (2 * m_c) * (m_g(i+length_x) -  m_g(i-length_x)) / (2 * m_b);
    Bmx(i,i+length_x*length_y) = -1 * Bmx(i,i-length_x*length_y);
    
    Bmy(i,i-1) = 1 / (2 * m_a) * (m_g(i+length_x*length_y) - m_g(i-length_x*length_y)) / (2 * m_c);
    Bmy(i,i+1) = -1 * Bmy(i,i-1);
    Bmy(i,i-length_x*length_y) = -1 / (2 * m_c) * (m_g(i+1) - m_g(i-1)) / (2 * m_a);
    Bmy(i,i+length_x*length_y) = -1 * Bmy(i,i-length_x*length_y);
    
    Bmz(i,i-1) = -1 / (2 * m_a) * (m_g(i+length_x) - m_g(i-length_x)) / (2 * m_b);
    Bmz(i,i+1) = -1 * Bmz(i,i-1);
    Bmz(i,i-length_x) = 1 / (2 * m_b) * (m_g(i+1) - m_g(i-1)) / (2 * m_a);
    Bmz(i,i+length_x) = -1 * Bmz(i,i-length_x);
         
    end

end