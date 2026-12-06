function [Dx, Dy, Dz] = TV_grad_improved(nx, ny, nz)
    % ��������������
    N = nx * ny * nz;
    
    % ��ʼ��ϡ����� Dx
    Dx = sparse(N, N);
    for k = 1:nz
        for j = 1:ny
            for i = 1:nx-1
                idx = (k-1)*nx*ny + (j-1)*nx + i;
                Dx(idx, idx) = -1;
                Dx(idx, idx+1) = 1;
            end
        end
    end
    
    % ��ʼ��ϡ����� Dy
    Dy = sparse(N, N);
    for k = 1:nz
        for j = 1:ny-1
            for i = 1:nx
                idx = (k-1)*nx*ny + (j-1)*nx + i;
                Dy(idx, idx) = -1;
                Dy(idx, idx+nx) = 1;
            end
        end
    end
    
    % ��ʼ��ϡ����� Dz
    Dz = sparse(N, N);
    for k = 1:nz-1
        for j = 1:ny
            for i = 1:nx
                idx = (k-1)*nx*ny + (j-1)*nx + i;
                Dz(idx, idx) = -1;
                Dz(idx, idx+nx*ny) = 1;
            end
        end
    end
end