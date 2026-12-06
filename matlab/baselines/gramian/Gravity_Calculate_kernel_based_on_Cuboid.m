function [kernel_G, length_x,length_y,length_z]=Gravity_Calculate_kernel_based_on_Cuboid(x_begin,x_end,y_begin,y_end,z_begin,z_end,m_a,m_b,m_c,N,dx,dy,datax_begin,datay_begin,z)

m_pho = 1;
G = 6.67 * 10 ^ (-11);

length_x = (x_end - x_begin) / m_a;
length_y = (y_end - y_begin) / m_b;
length_z = (z_end - z_begin) / m_c;

kernel_G=zeros(N(1)*N(2), length_x*length_y*length_z);

for ix = 1 : N(1)*N(2)
    
    y = datax_begin + floor((ix-1)/N(2)) * dy;
    x = datay_begin + mod(ix-1,N(2)) * dx;
    
    parfor iy = 1 : length_x*length_y*length_z 
        
        depth = floor((iy - 1) / (length_x * length_y)) + 1;
        temp = mod(iy - 1, length_x * length_y) + 1;
        row = floor((temp - 1)/length_x) + 1;
        line = mod(temp - 1, length_x) + 1;
        
        m_x0 = x_begin + m_a / 2 + m_a * ( line - 1);
        m_y0 = y_begin + m_b / 2 + m_b * ( row - 1);
        m_z0 = z_begin + m_c / 2 + m_c * (depth - 1);
        
        part1 = 0;
        part2 = 0;
        part3 = 0;
        
        for i=1:2
        for j=1:2
        for k=1:2
            
            fx = m_x0 + power(-1, k + 1) * m_a / 2;
            fy = m_y0 + power(-1, j + 1) * m_b / 2;
            fz = m_z0 + power(-1, i + 1) * m_c / 2;
            r = ((fx - x) ^ 2 + (fy - y) ^ 2 + (fz - z) ^ 2) ^ (1/2);
            part1 = part1 + power(-1, i + j + k + 1) * (fx - x) * log(fy - y + r);
            part2 = part2 + power(-1, i + j + k + 1) * (fy - y) * log(fx - x + r);
            part3 = part3 + power(-1, i + j + k + 1) * (fz - z) * atan2((fz - z) * r , ((fx - x)* (fy - y)));
            
        end
        end
        end
        
        delta_G =  - 1 * (part1 + part2 + part3) * G * m_pho * 10 ^ 8;

        
        %
        kernel_G(ix,iy) = delta_G;
    end
end