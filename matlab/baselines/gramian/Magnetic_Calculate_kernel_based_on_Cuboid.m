function [kernel_G, length_x,length_y,length_z]=Magnetic_Calculate_kernel_based_on_Cuboid(If,Df,m_I,m_A,x_begin,x_end,y_begin,y_end,z_begin,z_end,m_a,m_b,m_c,N,dx,dy,datax_begin,datay_begin,z)
% Based on Forward modeling of Cuboid model
% Liu, S., Hu, X., Zhang, H., Geng, M., Zuo, B., 2017. 3D magnetization vector inversion of magnetic data: improving and comparing methods, Pure and Applied Geophysics, 174, 4421-4444.
% m_M   Total magnetization intensity (A/m)
% m_I   Inclination  (Degree) (total)
% m_A  Declination               (total)
% If       Inclination  (Degree) (geomagnetic)
%Df      Declination               (geomagnetic)
% m_x0  X coordinate of Cuboid center 
% m_y0  Y coordinate of Cuboid center
% m_z0  Z coordinate of Cuboid center
% m_a   Length of Cuboid in X direction
% m_b   Length of Cuboid in Y direction
% m_c   Length of Cuboid in Z direction

% Hax   X-component magnetic anomaly
% Hay   Y-component magnetic anomaly
% Za    Z-component magnetic anomaly
% delta_T   Total-field anomaly
% Ta        Amplitude anomaly

% x The x-direction of the observation point
% y The y-direction of the observation point
% z The y-direction of the observation point

% N(N[ny,nx]) is the subdivision vector of the obervation data

m_A = 90 - m_A;
Df = 90 - Df;

I=m_I*pi/180;
A=m_A*pi/180;
If = If * pi / 180;
Df = Df * pi / 180;

m_M = 1;
Mx=m_M*cos(I)*cos(A);
My=m_M*cos(I)*sin(A);
Mz=m_M*sin(I);
mu0=4*pi*1.0e-7;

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
        
        Hax=0;
        Hay=0;
        Za=0;
        
        for i=1:2
        for j=1:2
        for k=1:2
            
           % The component of Hax
           Hax_part1=2*power(-1,k+j+i+1)*...
               atan(((m_z0+power(-1,i+1)*m_c/2-z)+(m_y0+power(-1,j+1)*m_b/2-y)+sqrt(power(m_x0+power(-1,k+1)*m_a/2-x,2)+power(m_y0+power(-1,j+1)*m_b/2-y,2)+power(m_z0+power(-1,i+1)*m_c/2-z,2)))/...
               (m_x0+power(-1,k+1)*m_a/2-x));
           Hax_part2=power(-1,k+j+i+1)*...
               log(sqrt(power(m_x0+power(-1,k+1)*m_a/2-x,2)+power(m_y0+power(-1,j+1)*m_b/2-y,2)+power(m_z0+power(-1,i+1)*m_c/2-z,2))+(m_z0+power(-1,i+1)*m_c/2-z));
           Hax_part3=power(-1,k+j+i+1)*...
               log(sqrt(power(m_x0+power(-1,k+1)*m_a/2-x,2)+power(m_y0+power(-1,j+1)*m_b/2-y,2)+power(m_z0+power(-1,i+1)*m_c/2-z,2))+(m_y0+power(-1,j+1)*m_b/2-y));
           
           % The component of Hay
            Hay_part1=power(-1,k+j+i+1)*...
                log(sqrt(power(m_x0+power(-1,k+1)*m_a/2-x,2)+power(m_y0+power(-1,j+1)*m_b/2-y,2)+power(m_z0+power(-1,i+1)*m_c/2-z,2))+(m_z0+power(-1,i+1)*m_c/2-z));
            Hay_part2=2*power(-1,k+j+i+1)*...
                atan(((m_z0+power(-1,i+1)*m_c/2-z)+(m_x0+power(-1,k+1)*m_a/2-x)+sqrt(power(m_x0+power(-1,k+1)*m_a/2-x,2)+power(m_y0+power(-1,j+1)*m_b/2-y,2)+power(m_z0+power(-1,i+1)*m_c/2-z,2)))/...
                (m_y0+power(-1,j+1)*m_b/2-y));
            Hay_part3=power(-1,k+j+i+1)*...
                log(sqrt(power(m_x0+power(-1,k+1)*m_a/2-x,2)+power(m_y0+power(-1,j+1)*m_b/2-y,2)+power(m_z0+power(-1,i+1)*m_c/2-z,2))+(m_x0+power(-1,k+1)*m_a/2-x));
            
           % The component of Za
            Za_part1=power(-1,k+j+i+1)*...
                log(sqrt(power(m_x0+power(-1,k+1)*m_a/2-x,2)+power(m_y0+power(-1,j+1)*m_b/2-y,2)+power(m_z0+power(-1,i+1)*m_c/2-z,2))+(m_y0+power(-1,j+1)*m_b/2-y));
            Za_part2=power(-1,k+j+i+1)*...
                log(sqrt(power(m_x0+power(-1,k+1)*m_a/2-x,2)+power(m_y0+power(-1,j+1)*m_b/2-y,2)+power(m_z0+power(-1,i+1)*m_c/2-z,2))+(m_x0+power(-1,k+1)*m_a/2-x));
            Za_part3=2*power(-1,k+j+i+1)*...
                atan(((m_y0+power(-1,j+1)*m_b/2-y)+(m_x0+power(-1,k+1)*m_a/2-x)+sqrt(power(m_x0+power(-1,k+1)*m_a/2-x,2)+power(m_y0+power(-1,j+1)*m_b/2-y,2)+power(m_z0+power(-1,i+1)*m_c/2-z,2)))/...
                (m_z0+power(-1,i+1)*m_c/2-z));
            
            %compute Hax, Hay and Za
           Hax=Hax+mu0/(4*pi)*(Mx*Hax_part1+My*Hax_part2+Mz*Hax_part3); 
           Hay=Hay+mu0/(4*pi)*(Mx*Hay_part1+My*Hay_part2+Mz*Hay_part3);
           Za=Za+mu0/(4*pi)*(Mx*Za_part1+My*Za_part2+Mz*Za_part3);
           
        end
        end
        end
        
        Hax=Hax*1.0e9;
        Hay=Hay*1.0e9;
        Za=Za*1.0e9;

        %compute delta_T
        delta_T=Hax*cos(If)*cos(Df)+Hay*cos(If)*sin(Df)+Za*sin(If);
        
        %compute Ta
        Ta=sqrt(Hax*Hax+Hay*Hay+Za*Za);
        
        %
        kernel_G(ix,iy) = delta_T;
    end
end