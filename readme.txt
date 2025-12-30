point_cacul.py 用于根据png图片计算生成点云图，测试算法对png图片生成点云图的性能
simulation.py 用于模拟数据生成点云并测试算法性能生成实验结果
运行方法：
python point_cacul.py
python simulation.py
对于point_cacul.py 可以替换input_images里面的图片进行分析，代码会自动检测该下面的图片进行生成
同时代码会先模拟几个png图片进行计算，确保在没有放入图片的情况下也能计算，如果要替换图片，自己找相关的图片放进去就可以了，目前只支持png原始图片处理。
python simulation.py
结果说明：
'result/png/experiment_results.png'：包含6个子图
点云密度分布
真实显著性分布
预测显著性分布
多视图融合结果
密度与显著性关系散点图
性能对比柱状图
'result/png/3d_visualization.png'：包含6个3D子图
3D点云密度
3D真实显著性
3D预测显著性
3D多视图融合
3D预测误差分析
3D密度权重分布
'result/png/analysis_charts.png'：包含4个子图
训练损失曲线
训练准确率曲线
参数敏感性分析柱状图
点密度分布直方图
'result/png/multi_view_examples.png'：4个多视图投影示例
'result/png/correlation_heatmap.png'：特征相关性热力图
'result/png/radar_chart.png'：方法对比雷达图
performance_tables.xlsx中结果如下：
表1：方法性能对比（不同方法在多个指标上的数值）
表2：消融实验（不同配置下的性能）
表3：不同密度区域性能分析
表4：计算复杂度分析


python point_cacul.py
结果说明：
png_based_results.png​：从PNG图像生成的点云及其密度、显著性预测等，展示从PNG图像生成点云的密度和显著性预测结果。
​png_3d_comparison.png​：3D可视化，比较不同图像的点云、密度、显著性和误差，不同图像点云的3D密度、显著性和误差对比。
​png_conversion_analysis.png​：分析图像到点云的转换过程，包括原始图像、强度分布、2D投影和深度分布，分析图像到点云转换的强度分布和深度分布。
​method_comparison.png​：比较不同方法的性能（精度、召回率、F1分数），不同点云显著性检测方法的性能对比。
​density_saliency_analysis.png​：分析密度与显著性的关系，包括散点图和误差分布，密度与显著性关系及误差分布分析。
png_performance_tables.xlsx的不同sheet中：
表1：图像类型性能（图像类型性能）
表2：参数影响分析（参数影响分析）
表3：转换质量评估（转换质量评估）
表4：算法组件贡献（算法组件贡献）