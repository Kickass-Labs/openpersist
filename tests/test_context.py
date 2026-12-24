from openpersist.server.context import Context


def fill(context, count, start=0):
    for i in range(start, start + count):
        context.add_frame(f"image{i}")
        context.add_answer("wait")


def images(context):
    return [
        part["image_url"]["url"]
        for m in context.messages()
        if isinstance(m["content"], list)
        for part in m["content"]
        if part["type"] == "image_url"
    ]


def test_prompt_only_grows_at_the_end_until_trimmed():
    context = Context("goal")
    fill(context, 1)
    before = context.messages()
    context.tell("Result of your action click: ok")
    fill(context, 1, start=1)
    assert context.messages()[: len(before)] == before


def test_trim_keeps_last_frames_and_moves_the_rest_to_notes():
    context = Context("goal", max_frames=6, keep_frames=2)
    fill(context, 1)
    context.tell("Result of your action click: ok")
    fill(context, 5, start=1)
    assert context.is_full
    context.trim("the export has started")
    assert images(context) == ["image4", "image5"]
    opening = context.messages()[1]["content"][0]["text"]
    assert "Result of your action click: ok" in opening
    assert "the export has started" in opening


def test_a_changed_goal_replaces_the_old_one_at_once():
    context = Context("old goal", max_frames=3, keep_frames=1)
    fill(context, 1)
    context.change_goal("new goal")
    fill(context, 1, start=1)
    assert "old goal" not in str(context.messages())
    assert context.messages()[1]["content"][0]["text"].startswith("Task: new goal")


def test_failed_decision_keeps_what_was_said():
    context = Context("goal")
    fill(context, 1)
    context.tell("a result")
    context.add_frame("lost")
    context.drop_unanswered()
    context.add_frame("next")
    assert images(context) == ["image0", "next"]
    assert context.turns[-1].text == "a result"


def test_repeated_note_is_kept_once():
    context = Context("goal", max_frames=3, keep_frames=1)
    fill(context, 3)
    assert context.trim("nothing has changed")
    fill(context, 2)
    assert not context.trim("nothing has changed")
    assert context.notes == ["nothing has changed"]


def test_one_repeated_result_does_not_push_out_other_notes():
    context = Context("goal", max_notes=3)
    for note in ("found the form", *["missed"] * 5, "typed the name"):
        context.remember(note)
    assert context.notes == ["found the form", "missed", "typed the name"]
    context.remember("sent it")
    assert context.notes == ["missed", "typed the name", "sent it"]
