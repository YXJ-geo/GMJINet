% first x-
% second y-
% finall z-
function [Dx,Dy,Dz] = grad(nx, ny, nz)

dx_1 = eye(nx);
dy_1 = eye(nx);
dy = eye(nx * ny);
dz = eye(nx * ny);
dy_1 = - dy_1;
dz = - dz;

for i = 2 : nx
    dx_1(i, i - 1) = -1;
end

Dx = eye(nx * ny * nz);
Dy = eye(nx * ny * nz);
Dz = eye(nx * ny * nz);

% Caculate Dx
for i = 1 : nx : nx * ny * nz
    
    for j = 1 : nx
    for k = 1 : nx
        
        Dx(i - 1 + j, i - 1 + k) = dx_1(j, k); 
        
    end
    end
    
end

% Caculate Dy
for i = 1 + nx: nx : nx * ny 
    
    for j = 1 : nx 
    for k = 1 : nx 
    dy(i - 1 + j, i - nx - 1 + k) = dy_1(j, k);
    end
    end
    
end

for i = 1 : nx * ny : nx * ny * nz
    
    for j = 1 : nx * ny
    for k = 1 : nx * ny
        Dy(i - 1 + j, i - 1 + k) = dy(j, k);
    end
    end
    
end

% Caculate Dz
for i = 1 + nx * ny: nx * ny : nx * ny * nz
    
    for j = 1 : nx * ny
    for k = 1 : nx * ny
        Dz(i - 1 + j, i - nx * ny - 1 + k) = dz(j, k);
    end
    end
    
end

Dxyz = Dx' * Dx + Dy' * Dy + Dz' * Dz;
end

