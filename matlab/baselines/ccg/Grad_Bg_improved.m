function [Bgx, Bgy, Bgz] = Grad_Bg_improved(m_m, length_x, length_y, length_z, m_a, m_b, m_c)
    % ��������������
    N = length_x * length_y * length_z;
    
    % ��ʼ��ϡ�����
    Bgx = sparse(N, N);
    Bgy = sparse(N, N);
    Bgz = sparse(N, N);
    
    for i = 1 : N
        depth = floor((i - 1) / (length_x * length_y)) + 1;
        temp = mod(i - 1, length_x * length_y) + 1;
        row = floor((temp - 1)/length_x) + 1;
        line = mod(temp - 1, length_x) + 1;
        
        if row ~= 1 && line ~= 1 && depth ~= 1 && row ~= length_y && line ~= length_x && depth ~= length_z
            Bgx(i, i - length_x) = -1 / (2 * m_b) * (m_m(i + length_x * length_y) - m_m(i - length_x * length_y)) / (2 * m_c);
            Bgx(i, i + length_x) = -1 * Bgx(i, i - length_x);
            Bgx(i, i - length_x * length_y) = 1 / (2 * m_c) * (m_m(i + length_x) - m_m(i - length_x)) / (2 * m_b);
            Bgx(i, i + length_x * length_y) = -1 * Bgx(i, i - length_x * length_y);
            
            Bgy(i, i - 1) = 1 / (2 * m_a) * (m_m(i + length_x * length_y) - m_m(i - length_x * length_y)) / (2 * m_c);
            Bgy(i, i + 1) = -1 * Bgy(i, i - 1);
            Bgy(i, i - length_x * length_y) = -1 / (2 * m_c) * (m_m(i + 1) - m_m(i - 1)) / (2 * m_a);
            Bgy(i, i + length_x * length_y) = -1 * Bgy(i, i - length_x * length_y);
            
            Bgz(i, i - 1) = -1 / (2 * m_a) * (m_m(i + length_x) - m_m(i - length_x)) / (2 * m_b);
            Bgz(i, i + 1) = -1 * Bgz(i, i - 1);
            Bgz(i, i - length_x) = 1 / (2 * m_b) * (m_m(i + 1) - m_m(i - 1)) / (2 * m_a);
            Bgz(i, i + length_x) = -1 * Bgz(i, i - length_x);
        end
    end
end