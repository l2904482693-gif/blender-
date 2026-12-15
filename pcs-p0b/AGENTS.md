# Penrose Pixel 开发规则

主工作目录为 dev。基线为本地 Git 标签 baseline-1.8.0 和同级 baseline180 副本。先读 ARCHITECTURE.md、ART_DIRECTION.md、ROADMAP.md、CHANGELOG.md 和最新实验报告。Penrose_Pixel_Maintenance.md 保留历史背景。2.0 是候选目标，通过实际渲染和用户验收后再更新清单。保留原始素材、测试基线和旧包，不提交个人路径、渲染产物或素材，不自动发布、覆盖安装或推送。

每轮先检查 Git 状态，分清用户改动。只在副本中运行测试，test170.py 和 test180_track.py 会重建本地 Linkage 工程。独立 Blender 5.3 实例运行后台测试。GUI 脚本会退出 Blender，绝不在用户编辑窗口执行。材质、节点、几何、相机和输出设置须保持不变或在 finally 恢复。新开关默认关闭，提供中文提示和兼容测试。每阶段保存同一渲染输入、左右对照 PNG、参数、日志、时间及失败样例。不要把模拟、代理指标或 API 枚举当作实测功能。先完成 P0 的真实模型验收，再推进 P1、P2。

## 本地复测

在 dev 中运行，按本机安装位置设置 BLENDER_EXE。逐条检查退出码和 PASS 标记。后台脚本按顺序执行，以免同时改写测试文件。

~~~powershell
$bl = $env:BLENDER_EXE
foreach ($case in 'test_tips','test_direction','test140','test170','test180','test180_track','test_p0','test_p0_boundaries','test_p0_motion','test_p0_station') {
    & $bl -b --factory-startup --python-exit-code 1 -P "$case.py"
    if ($LASTEXITCODE -ne 0) { throw $case }
}
.\verify_baseline.ps1
& $bl --factory-startup Habitat_09.blend --python-exit-code 1 -P test_p0_gui.py
Get-Content work\gui_p0.log
~~~

新建隔离测试区时，先复制只读基线及输入场景。test_p0.py -- --baseline 仅限在独立基线副本首次建档，需用 1.8.0 插件和原始 Habitat_09、Linkage180，保存 work/p0 后再复制到开发副本。常规复测不传该参数。

独立窄条路径复测顺序见 P0_STRIPS.md。窄条测试需另核对亮度差、遮挡和 Alpha，并与相同全局强度下的关闭状态比较。
