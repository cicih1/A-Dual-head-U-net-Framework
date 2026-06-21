% 设置图像文件夹路径
folder_path = './exp'; % 替换为你图像文件夹的路径
image_files = dir(fullfile(folder_path, '*.jpg')); % 读取文件夹中的所有png图像文件

% 遍历文件夹中的所有图像
for i = 1:length(image_files)
    % 读取当前图像
    img = imread(fullfile(folder_path, image_files(i).name));
    
    % 显示图像
    figure;
    imshow(img);
    title(['Image: ', image_files(i).name]);
    hold on; % 保持当前图像，不刷新

    % 获取两条直线的点
    disp(['点击选择第一条直线的两个点 (图像: ', image_files(i).name, ')']);
    [x1, y1] = ginput(2); % 第一条直线的两个点
    disp(['点击选择第二条直线的两个点 (图像: ', image_files(i).name, ')']);
    [x2, y2] = ginput(2); % 第二条直线的两个点

    % 绘制直线
    plot([x1(1), x1(2)], [y1(1), y1(2)], 'r', 'LineWidth', 2); % 第一条直线
    plot([x2(1), x2(2)], [y2(1), y2(2)], 'b', 'LineWidth', 2); % 第二条直线

    % 计算斜率
    m1 = (y1(2) - y1(1)) / (x1(2) - x1(1)); % 第一条直线的斜率
    m2 = (y2(2) - y2(1)) / (x2(2) - x2(1)); % 第二条直线的斜率

    % 计算两条直线的夹角（单位：弧度）
    angle_rad = atan(abs((m1 - m2) / (1 + m1 * m2)));

    % 将弧度转化为角度
    angle_deg = rad2deg(angle_rad); % 转换为度数

    % 显示夹角
    disp(['The angle between the two lines in ', image_files(i).name, ' is: ', num2str(angle_deg), ' degrees']);
end
