# RTranslator native integration assessment

## Upstream project

- Repository: https://github.com/niedev/RTranslator
- Reference release: `v3.00`
- License: Apache-2.0 (retain upstream LICENSE and NOTICE when redistributing)
- Android implementation: Java application module `app`, Android Gradle Plugin
  8.2.2, minSdk 28, target/compile SDK 36, NDK 28, native C++/CMake code.
- Translation and speech recognition run locally after first-run model downloads.

## Why this is not a JavaScript-only integration

The current Chat-Core repository is a FastAPI service plus a single HTML/JavaScript
client. It has no Android Gradle application. RTranslator is not published as a
standalone Android AAR: its upstream `app` module uses
`com.android.application`, owns its Application class, resources, activities,
services, native C++ build and model lifecycle. Its ConversationService is not
exported, and the exported VoiceTranslationActivity does not expose a documented
third-party IPC contract for passing translated audio/text back to Chat-Core.

Launching the RTranslator app from a browser or adding a button would only open a
separate application. That is not an embedded engine and must not be presented as
a completed integration.

## Required native work

1. Create a dedicated Chat-Core Android Gradle application (Kotlin host).
2. Refactor the upstream RTranslator application module into an embeddable
   Android library/engine while preserving its Apache-2.0 notices and native
   dependencies. This includes extracting the recognizer, translator, model
   downloader and TTS lifecycle from the upstream Application/UI assumptions.
3. Add a bound foreground service with a documented AIDL/Binder interface:
   initialize models, set source/target languages, start/stop capture, emit
   source transcript, translated text and synthesized audio, and report model
   readiness/errors.
4. Connect that service to the Chat-Core native call/audio layer. Keep offline
   audio local to the device; do not upload it to Render.
5. Build arm64 APKs, test model download/resume, microphone permissions,
   Bluetooth routing, thermal/RAM use, and real two-device conversation.

## Language and licensing checks

The upstream README lists both Arabic and French among its supported languages, so this is the more promising offline path for the Arabic/French pair. The source repository is Apache-2.0, but its README also identifies third-party model/library components with separate terms (including an older NLLB model marked non-commercial). RTranslator 3.0 changes the model choices; every selected model and bundled dependency must be audited individually before any commercial release. Do not infer that every downloadable model is Apache-2.0 merely because the app source is.

## Important upstream constraints

- The upstream native build currently sets `abiFilters 'arm64-v8a'`; other
  architectures are not automatically supported.
- First launch downloads approximately 1.2 GB of speech and translation models.
- RTranslator's conversation feature is designed around its own Bluetooth
  communicator and pairing workflow. It cannot be assumed to provide a
  network-call translation callback without refactoring.
- The upstream project contains Git submodules for sentencepiece, bergamot,
  protobuf and fastText. A source import must preserve those submodule pins.

No fake offline-translation adapter or nonfunctional UI toggle has been added.
