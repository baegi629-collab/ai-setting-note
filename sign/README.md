# 내 이름을 싸인으로

한글 이름(2~4글자)을 넣으면 싸인 여섯 개가 나옵니다. 하나를 골라 그림으로 저장합니다.

[바로 쓰기](https://baegi629-collab.github.io/ai-setting-note/sign/)

- AI가 한글 획을 쓰고, `flow.js`가 그 획을 싸인처럼 흘려 씁니다.
- 이름과 싸인은 쓰는 사람의 기기 안에서만 처리합니다. 다른 곳으로 보내지 않습니다.

## 출처와 이용 조건

- 한글 획 모델과 계산 코드: [Hilokal/korean-handwriting](https://github.com/Hilokal/korean-handwriting) (hangul.ink). 코드 MIT, Copyright (c) 2026 Jonathan Baudanza ([전문](model/LICENSE.txt)). 모델과 자료 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/deed.ko). Korean handwriting stroke dataset by Jonathan Baudanza, handwriting by Jo YW. 획은 흘려 쓴 모양으로 바꿨습니다.
- onnxruntime-web: MIT, Copyright (c) Microsoft Corporation ([전문](ort/LICENSE.txt)).
