function [] = plot_cuboid(m_x,m_y,m_z,ma,mb,mc)
SL = [ma;mb;mc];
CV = [m_x;m_y;m_z];
colr = [0.8 0.8 0.8];
alph = 1;
verts = zeros(3,8);

x = 0.5 * SL(1) * [-1 1 1 -1 -1 1 1 -1]';
y = 0.5 * SL(2) * [1 1 1 1 -1 -1 -1 -1]';
z = 0.5 * SL(3) * [-1 -1 1 1 1 1 -1 -1]';

for i = 1 : 8
      verts(:,i) = [x(i);y(i);z(i)] + CV;
end

faces = [1 2 3 4;
            5 6 7 8;
            4 3 6 5;
            3 2 7 6;
            2 1 8 7;
            1 4 5 8];
        
patch('Faces',faces,'Vertices',verts','FaceColor',colr,'FaceAlpha',alph);
axis([0,1000,0,1000,-1000,0]);
view(3);
hold on
end