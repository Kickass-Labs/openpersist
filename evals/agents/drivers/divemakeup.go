// Dive Makeup's own live client, with nothing but its settings changed.
package main

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"time"

	"github.com/web-casa/divemakeup/internal/adapters/realtime/openai"
	"github.com/web-casa/divemakeup/internal/config"
	"github.com/web-casa/divemakeup/internal/domain"
	"github.com/web-casa/divemakeup/internal/engine/realtime"
)

func must[T any](value T, err error) T {
	if err != nil {
		panic(err)
	}
	return value
}

func main() {
	files := os.Getenv("FILES")
	picture := must(os.ReadFile(filepath.Join(files, "frame.jpg")))
	speech := must(os.ReadFile(filepath.Join(files, "speech24.pcm")))

	secrets := config.NewMemorySecretStore()
	if err := secrets.Set(config.SecretKeyOpenAIAPIKey, []byte("any text")); err != nil {
		panic(err)
	}
	settings := config.DefaultConfig()
	settings.Provider.Active = config.ProviderOpenAI
	policy := must(config.BuildSessionPolicy(config.SessionPolicyInput{
		Config: settings, SessionID: "openpersist", Epoch: 1, PinnedDisplayID: "display",
	}))
	live := must(openai.NewProvider(openai.Options{Secrets: secrets}))
	ctx, stop := context.WithTimeout(context.Background(), 40*time.Second)
	defer stop()
	if err := live.Connect(ctx, policy); err != nil {
		panic(err)
	}

	for i, spoken := range []bool{false, true} {
		turn := realtime.TurnInput{
			SessionID: policy.SessionID(), Epoch: 1, TurnID: fmt.Sprintf("turn-%d", i),
			Observation: &domain.ObservationSnapshot{
				ObservationID: fmt.Sprintf("screen-%d", i), DisplayRevision: 1, TargetRevision: 1,
				Layout: domain.CompositionLayout{
					EncodedSize: domain.Size{Width: 1280, Height: 800},
					Tiles:       []domain.DisplayTransform{{DisplayID: "display"}},
				},
				EncodedJPEG: picture,
			},
		}
		// The scripted model names the screen that it was shown, as a real one would.
		if err := os.WriteFile(filepath.Join(files, "frame-id"), []byte(turn.Observation.ObservationID), 0o600); err != nil {
			panic(err)
		}
		if spoken {
			fmt.Println("--- spoken")
			for at := 0; at < len(speech); at += 4800 {
				turn.AudioPCM16 = append(turn.AudioPCM16, speech[at:min(at+4800, len(speech))])
			}
		} else {
			fmt.Println("--- typed")
			turn.Text = "Press the export button"
		}
		if err := live.SubmitTurn(ctx, turn); err != nil {
			panic(err)
		}
		drawn, said := false, false
		for done := false; !done; {
			select {
			case event := <-live.Events():
				fmt.Println(event.Kind, event.TurnID, event.Text, event.Annotations, event.ReasonCode, event.Err)
				drawn = drawn || event.Kind == realtime.EventAnnotationBatch
				said = said || event.Kind == realtime.EventTranscriptDelta
				done = event.Kind == realtime.EventTurnComplete
			case <-ctx.Done():
				panic("no answer")
			}
		}
		if !drawn || !said {
			panic("something is missing")
		}
	}
	_ = live.Close()
	fmt.Println("FINISHED")
}
