%  Conjugate Gradient
%  s    ��������
%  r    ǰ�����μ�������
%  rr   Ϊr^T*r 
%  t    Ϊ����
%  p   Ϊ��������

%%
function [x]=CG(A,b)

[m,n]=size(A);
s = 0;       
rr = 1;       
x = zeros(m , 1);  % ������ʼ����x
p = NaN(m , 1);  % ˵��pΪ������
k = 0;
for i = 1 : m
    k = k + b(i) ^ 2;
end
%%
while  s<100
    
    rr_temp = rr;
    temp = A * x;
    r = b - temp; 
    rr = 0;
    for i = 1 : m
        rr = r(i) * r(i) + rr;
    end

    beta = rr / rr_temp;
    if  s == 0 
       for i = 1 : m
       p(i) = r(i); 
       end
    else
       for i = 1 : m
       p(i) = r(i) +beta * p(i); 
       end
    end
    
    Ap = A * p;
    pAp = 0;
    for i = 1 : m
        pAp = pAp + p(i) * Ap(i);
    end
    t = rr / pAp;
    
    for i = 1 : m
        x(i) = x(i) + t * p(i);
      
    end
    s = s + 1;   
end
end