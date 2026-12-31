# v0.11.64　归档校验说明

每批封存标准输出，不向策略暴露任何终局评分。下列摘要来自各次 CPU 执行，校验文件字节、逐流总数、配对区间及独立实现的样本规模，见 [归档测试](../tests/test_stream_archive.py)。

| 文件 | SHA-256 |
|---|---|
| [ident59.json](stream/ident59.json) | 6c32b5d1e00f243dce533b8e3a2034edb7c22a3339c141cdc3b46ba492155eba |
| [math60.json](stream/math60.json) | 07dbb7c74b07474d2721babb6daeb141da38ca6c7047969259a06fb5ec7d7889 |
| [dev61.json](stream/dev61.json) | ee755f15479b2a79a58f20b3ee52670eea3896a4c48bf8eee839d4a71c946a36 |
| [pair62.json](stream/pair62.json) | b076d505124c6fbf3f13bda9f8af756add52db783023e449570aac9e21a85ccf |
| [hold63.json](stream/hold63.json) | 6934fe92d9f93d2586b254bc5099fe2d96d96bea26bd5f74573519e501d9a6db |
| [recover64.json](stream/recover64.json) | e3c32a208df18bf192058a648b192f439b2051416b4d144ad2e47efbfa519f11 |
| [trace64.json](stream/trace64.json) | ac8fc38bad2a6d7f4acc85dd3db54b277158bed164c653af9cc6c4bfff217a91 |

    .venv/bin/python -B -m pytest -q tests/test_stream*.py tests/test_revise*.py
    sha256sum docs/stream/*.json

原始结果位于服务器原仓库 results 目录，以 dav_stream、版本号和执行时提交短号开头。复算使用标准输出直接比较，原结果不覆盖。
