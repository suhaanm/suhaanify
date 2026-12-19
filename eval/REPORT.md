# Suhaanify evaluation

All scoring ran locally. **Flagged** = share of texts an AI detector labels as AI-written (lower is better; real human text is the reference). Detectors: desklib, fakespot, hcroberta, plus a Binoculars-style perplexity test (threshold set so 5% of my real writing is flagged).

| Group | n | desklib flagged | fakespot flagged | hcroberta flagged | Binoculars flagged | words/line | commas/100w | ! per 100w | dashes/100w |
|---|---|---|---|---|---|---|---|---|---|
| My real writing (held out) | 130 | 75% | 7% | 0% | 5% | 8.62 | 0.58 | 0.77 | 0.0 |
| AI drafts (inputs) | 158 | 87% | 60% | 29% | 30% | 17.2 | 5.81 | 3.24 | 0.08 |
| suhaanify-final (single sample) | 158 | 83% | 13% | 2% | 15% | 11.11 | 0.89 | 0.54 | 0.0 |
| suhaanify-final (best of 6) | 158 | 82% | 11% | 1% | 9% | 11.27 | 0.8 | 0.48 | 0.0 |
| My real emails/essays (held out) | 10 | 40% | 20% | 0% | 10% | 46.98 | 7.49 | 2.49 | 0.0 |
| AI-drafted emails/essays (inputs) | 26 | 96% | 81% | 23% | 50% | 38.58 | 6.26 | 1.26 | 0.07 |
| suhaanify-final emails/essays (best of 6) | 26 | 85% | 42% | 8% | 15% | 38.28 | 4.87 | 1.4 | 0.0 |
| suhaanify-final emails/essays written from a brief | 13 | 69% | 46% | 15% | 8% | 58.74 | 2.46 | 0.62 | 0.0 |

## Does it sound like me, and does it keep the meaning?

Authorship test (my texts vs my friends' texts, char n-grams): AUC 0.859 on held-out data; mean P(me) is 0.708 for my real texts and 0.292 for my friends'.

| Model output | P(me) on texts | Meaning kept vs input (cosine) | Similarity to my real version | Outputs with warnings |
|---|---|---|---|---|
| suhaanify-final:raw | 0.694 | 0.878 | 0.893 |  |
| suhaanify-final:output | 0.689 | 0.906 | 0.897 | 0.0% |

For reference, my real text vs the AI draft of it has cosine 0.861.

## How to read this

* **Texts** score close to my real texts on every detector except desklib, which flags 3 in 4 of my genuine pre-AI texts too, so it cannot tell short casual messages apart at all.
* **Emails and essays** start out far more AI-like and stay harder: the rewrite cuts detection a lot, but some detectors still flag them about twice as often as my real prose. Short, plain drafts in, short outputs out work best; long polished AI essays keep some of their structure.
* Held-out = my real writing the model never saw, with an AI-written draft of it as input. Fresh = 36 drafts written from scratch in typical assistant style (no real version exists).
* Detection numbers are a snapshot of three open detectors and one zero-shot test; commercial detectors differ and change over time, so none of this is a guarantee.

## Unseen AI-written drafts → suhaanify-final

Made-up drafts in typical assistant style, never seen in training. All people and situations in them are invented for testing. Outputs are shown as picked by best-of-6, mistakes included.

**t01 · text · rewrite**

> Hey! Just wanted to let you know that I'm running about 15 minutes late — the tube is delayed. Sorry about that! Feel free to grab a table and I'll be there as soon as I can.

```
Ohh I'm running 15 mins late
Tube delayed
Sorry
Grab a table and I'll come as soon as possible
```

**t02 · text · rewrite**

> Congratulations on getting the internship! That's absolutely amazing news — you really deserve it after all the hard work you put in. We should definitely celebrate this weekend!

```
Congrats
You got the internship
Wow
You deserve it after all that hard work you put in
We should celebrate this weekend
```

**t03 · text · rewrite**

> I completely understand if you're busy, but would you be able to send me the notes from today's lecture? I unfortunately missed it because I wasn't feeling well.

```
Yeah can you send me the notes of todays lecture
I wasn't feeling well though
```

**t04 · text · rewrite**

> Honestly, I think the second option is better. It's cheaper, it's closer to campus, and the reviews are a lot more positive. Let me know what you think!

```
What a second that's so much better
It's cheaper
Closer to campus
And reviews are so much more positive
Let me know
```

**t05 · text · rewrite**

> Haha, that's hilarious! I can't believe he actually said that in front of the whole class. I would have been so embarrassed.

```
Haha that's so hilarious
I can't believe he actually said that in front of the whole class
I'd be so embarrassed
```

**t06 · text · rewrite**

> Hi Mom! I just landed safely in London. The flight was a bit bumpy but overall fine. I'll call you once I get to my accommodation and settle in.

```
Mom
I landed safely in London
The flight was a bit bumpy but overall fine
I'll call you once I reach my accommodation and settle in
```

**t07 · text · rewrite**

> Are we still on for the hackathon this Saturday? I was thinking we could meet at 9am to set everything up before it officially starts. Also, don't forget to bring your charger!

```
Are we on for hackathon this Saturday??
I was thinking we can meet at 9am to set everything up before it starts officially
Don't forget to bring your charger
```

**t08 · text · rewrite**

> I'm so sorry for not replying earlier — this week has been absolutely crazy with deadlines. Can we catch up tomorrow instead?

```
Sorry I didn't reply earlier
This week was so crazy with deadlines
Can we catch up tomorrow instead
```

**t09 · text · rewrite**

> That match last night was incredible! The comeback in the second half was unbelievable. I genuinely thought it was over at 2-0.

```
That match last night was so good
The comeback in the second half was unbelievable
I even genuinely thought it was over at 2-0
```

**t10 · text · rewrite**

> No worries at all! Take your time, there's no rush. Just let me know whenever you've had a chance to look at it.

```
No worries take time
There's no rush
Just let me know when you've got a chance to look at it
```

**t11 · text · rewrite**

> Quick question: do you know if the problem sheet is due on Friday or Monday? I've seen conflicting information and I want to make sure I don't miss the deadline.

```
Which problem sheet is due Friday
Or Monday
```

**t12 · text · rewrite**

> I'm thinking of ordering food tonight. Would you prefer pizza or Indian? I'm leaning towards Indian, but I'm happy with either.

```
Order food tonight
Pizza or Indian
I'm leaning towards Indian but either works
```

**e01 · email · rewrite**

> Dear Professor Williams,
> 
> I hope this email finds you well. I am writing to kindly request a short extension on the Linear Algebra coursework, which is currently due this Friday. Unfortunately, I have been unwell for the past few days and have been unable to make sufficient progress. Would it be possible to submit it by next Wednesday instead?
> 
> Thank you very much for your understanding and consideration.
> 
> Best regards,
> Suhaan

```
Respected Professor Williams,

Please find attached my email request for a short extension on the Linear Algebra course work which is due this Friday. Unfortunately, I have been unwell the past few days and haven't been able to make sufficient progress on it. Is it possible to submit it by next Wednesday instead?

Thank You!

Regards,

Suhaan
```

**e02 · email · rewrite**

> Hi Sarah,
> 
> Thank you so much for taking the time to speak with me yesterday about the Quant Research Internship. I really enjoyed learning more about the team's work on market microstructure, and our conversation has only strengthened my interest in the role. Please don't hesitate to reach out if you need any additional information from me.
> 
> Looking forward to hearing from you.
> 
> Best,
> Suhaan

```
Hi Sarah,

Thanks so much for taking time to speak with me yesterday about Quant Research Internship! I was really engaged in the discussion on team's work on market microstructure and it opened up my interest further for this role. Please do reach if you need any more info from me.

Regards,

Suhaan
```

**e03 · email · rewrite**

> Hello,
> 
> I am reaching out regarding my order #48213, which was supposed to arrive last Tuesday. Unfortunately, it has still not been delivered, and the tracking page has not updated in several days. Could you please look into this and let me know the current status? I would appreciate a refund if the package cannot be located.
> 
> Kind regards,
> Suhaan Mobhani

```
Hello
Order #48213 is supposed to have reached on last Tuesday but hasn't yet. Tracking page on order #48213 doesn't update in several days. Can I please know if it can be found. In case of loss, a refund will be provided.

Regards,
Suhaan Mobhani
```

**e04 · email · rewrite**

> Dear Dr. Chen,
> 
> I am a first-year Computing student at Imperial College London, and I came across your recent paper on adversarial robustness in large language models. I found your work on prompt injection particularly fascinating, as it closely relates to a project I am currently building. I was wondering whether you might be open to a brief meeting to discuss potential research opportunities in your group this summer.
> 
> Thank you for your time, and I look forward to hearing from you.
> 
> Sincerely,
> Suhaan Mobhani

```
Respected Dr. Chen,

I am a first-year Computing student at Imperial College London and have recently come across your recent paper on adversarial robustness in large language models. Your work on prompt injection was particularly fascinating, as it relates closely to the project I am building on. Did you perhaps consider sharing some time to discuss potential research opportunities with your group for the summer?

Thank You!

Regards,
Suhaan Mobhani
```

**e05 · email · rewrite**

> Hi team,
> 
> Just a quick update on the project. I've finished the backend authentication flow and pushed the changes to the main branch. The next step is integrating the payment system, which I'm planning to start on Monday. Let me know if you have any questions or concerns.
> 
> Thanks,
> Suhaan

```
Hi team,

Just a note on the project
I've finished the backend authentication and pushed the changes to the main branch
Next up is integrating the payment system starting on Monday
Let me know any concerns 😭
```

**e06 · email · rewrite**

> Dear Mr. Kapoor,
> 
> I wanted to take a moment to express my heartfelt gratitude for your guidance over the past few years. Your encouragement played a pivotal role in my journey, and I genuinely would not have reached Imperial without your support. I hope to visit the school when I'm back in Mumbai over the winter break.
> 
> Warm regards,
> Suhaan

```
Dear Mr. Kapoor,

It was really great to have you guide me through my career so far these past few years! Your encouragement and motivation has played a vital role in my journey towards success. I would not have reached Imperial without your support!

I will love to visit the school when I am back in Mumbai during the winter break.

Regards,
Suhaan
```

**e07 · email · rewrite**

> Dear Hiring Team,
> 
> I am excited to submit my application for the Software Engineering Intern position. As a Computing student with experience in Python, TypeScript, and machine learning, I believe I would be a strong fit for your team. I have attached my CV and would welcome the opportunity to discuss how I can contribute.
> 
> Best regards,
> Suhaan Mobhani

```
Respected Hiring Team,

I am submitting my application for the Software Engineering Intern position. As a Computing student with expertise in Python, TypeScript, and machine learning, I believe I would make a great addition to your team.

I have attached my CV.

Looking forward to hearing from you soon.

Regards,
Suhaan Mobhani
```

**e08 · email · rewrite**

> Hi Ananya,
> 
> I hope you're doing well! I wanted to check whether you'd still be interested in co-organising the maths competition this year. We'd need to finalise the problem set by the end of January, so it would be great to have a call sometime next week to plan things out.
> 
> Cheers,
> Suhaan

```
Hi Ananya!

Are you doing fine? I was still interested in co-organising this year's maths competition. We'll need to finalize the problems by end of January so it would be nice if we could have a call sometime next week to plan.

Cheers,
Suhaan
```

**s01 · essay · rewrite**

> Mathematics has always been more than just a subject for me; it has been a lens through which I view the world. From a young age, I was captivated by the elegance of patterns and the satisfaction of solving complex problems. Competing in olympiads taught me resilience, as each setback became an opportunity to grow and refine my thinking.

```
Mathematics has always been more than just a subject for me; it's always been through mathematics that I view the world. I've always found great pleasure in seeing my own patterns and solving complex problems from a young age. My journey of competing in olympiads has taught me resilience. Every setback is an opportunity to learn, grow, and refine my thinking.
```

**s02 · essay · rewrite**

> Artificial intelligence is rapidly transforming the way we learn. AI tutors can provide personalised feedback at scale, adapting to each student's pace and identifying gaps in understanding. However, this technology also raises important concerns about academic integrity, data privacy, and the risk of students becoming overly reliant on automated assistance.

```
Artificial intelligence is transforming the way we learn. AI Tutors can provide personalised feedback at scale and adapt to each student's pace and identify gaps in their understanding. However, there are also concerns about academic integrity, privacy, and relying too much on AI for assistance.
```

**s03 · essay · rewrite**

> One of the most challenging experiences of my life was co-founding an international mathematics competition. Coordinating with participants across different time zones, building the online platform from scratch, and managing a team of volunteers pushed me far beyond my comfort zone. Through this process, I learned that leadership is less about having all the answers and more about enabling others to do their best work.

```
The most challenging one was co-founding an international mathematics competition. That involved coordinating with participants across different time zones and building the online platform from scratch. The team of volunteers I had to manage to push me beyond my comfort zone. One lesson I learned through this is leadership doesn't necessarily involve having all the answers but rather enabling others to do their best work.
```

**s04 · essay · rewrite**

> Social media has fundamentally reshaped how teenagers form and maintain relationships. While platforms like Instagram and Snapchat make it easier to stay connected, they can also foster comparison, anxiety, and a constant pressure to present a curated version of oneself. Striking a healthy balance requires both individual awareness and thoughtful design choices from technology companies.

```
Social media has fundamentally reshaped how teenagers form and maintain relationships. Now instead of talking to people, they are always on social platforms like Instagram and Snapchat, making it easy to stay connected with people but also keeping them in a cycle of comparison, anxiety and constant pressure to show off their lives in a curated fashion. One way for teenagers to strike a healthy balance would be through individual awareness and by making conscious choices when designating certain tech companies as a priority.
```

**s05 · essay · rewrite**

> Climate change represents one of the most pressing challenges facing humanity today. Rising global temperatures are leading to more frequent extreme weather events, threatening food security and displacing vulnerable communities. Addressing this crisis will require coordinated international action, significant investment in renewable energy, and meaningful changes to individual consumption habits.

```
Climate change is one of the biggest challenges facing our planet today. The rising temperatures have already given way to more extreme weather events which are threatening food security, livelihoods and communities. To combat this we need to work together on a global level, invest in renewable energy sources, and make changes in our individual consumption patterns
```

**s06 · essay · rewrite**

> Moving to London for university was both exhilarating and daunting. Navigating a new city, managing my own finances, and adjusting to a vastly different academic environment required a level of independence I had never needed before. Yet, these challenges ultimately helped me discover new strengths and build a sense of self-reliance that I value deeply.

```
Moving to London for university was both exhilarating and daunting. Navigating a new city, managing my own finances, and adjusting to a vastly different academic environment required a level of independence I had never needed before! Yet, these challenges ultimately helped me discover new strengths and build a sense of self-reliance that I value deeply
```

**s07 · essay · rewrite**

> In conclusion, while standardized testing provides a convenient metric for comparing students, it fails to capture the full spectrum of a student's abilities. Creativity, collaboration, and perseverance are crucial skills that cannot be measured through a single exam. Therefore, universities should adopt a more holistic approach to admissions.

```
Standardized tests measure our ability to compare students but not all aspects of student learning and skills. Creativity, and collaboration are very important skills which can't be measured in a single test. Perseverance is another important skill but again cannot be measured through an exam. This is why universities should adopt a holistic approach to admissions.
```

**s08 · essay · rewrite**

> Algorithmic trading competitions offer a unique window into the intersection of mathematics, programming, and economics. Participating in IMC Prosperity taught me how to translate theoretical ideas into robust strategies under real constraints, and how to iterate quickly when initial assumptions proved wrong.

```
Algorithmic trading competitions give you a peek at what's at the intersection of maths, programming, and economics. The IMC Prosperity taught me how to translate my theoretical ideas into robust trading strategies which worked under real constraints and taught me how to iterate quickly when I realised that my initial assumptions were wrong.
```

**b01 · text · write**

> Tell your friend you can't make it to dinner tonight because you have a problem sheet due at midnight, and ask if Sunday works instead.

```
Can't go for dinner
Problem sheet due at midnight
Can we say dinner on Sunday
```

**b02 · text · write**

> Ask your sister how her exams went and tell her you're proud of her.

```
How are your exam
I'm so proud of you
```

**b03 · text · write**

> Tell your teammate the demo crashed during the presentation but the judges still seemed to like the idea.

```
The demo crashed during presentation
Judges still liked the idea
```

**b04 · email · write**

> Email your tutor saying you'll miss Thursday's tutorial because of a hospital appointment, and ask whether you can join another group's session that week.

```
Sorry Thursday
Hospital appointment
Can I join another group
Best

Suhaan
```

**b05 · email · write**

> Email a startup founder you met at a networking event, thanking them for the chat about AI tutoring and asking if they'd be open to a 20 minute call next week.

```
Hi,

Thanks for the last night of AI tutoring

Are you open to a 20 min call next week?

Regards,
Suhaan
```

**b06 · essay · write**

> Write a short paragraph about why you enjoy building things more than just studying theory, mentioning a project you built.

```
I really enjoy building things, because it's like I get to see how the ideas become real objects. Theories are studied in the lecture hall in the form of a chapter or a page on a screen, but once you pick up some tool and start working, you feel the weight of wood or the smoothness of metal in your hands. It's not only about following instructions, it's about understanding the process from start to finish.

Last winter I built a bridge out of cardboard and straws. I measured every angle with precision, cut the pieces accurately, glued them together until it was sturdy enough to carry a small ball. I watched it go through a whole circuit without breaking at any stage. I got that feeling of satisfying satisfaction when it held on without breaking, which would not be possible from an essay. It taught me how to think about problems and solve them with hands instead of words
```

**b07 · essay · write**

> Write a paragraph reflecting on what you learned from losing a competition you expected to win.

```
Losing that was worse than winning it would have been because of all the time I spent preparing for it and believing that I'd win. When the final bell rang out, I knew my efforts had gone to waste, since it was only after thinking about how much I was willing to work for something I never truly owned, which was a loss in itself. The silence after I walked away from there was heavy but also filled with thoughts of how much I was willing to work for something I never really owned.
```

**b08 · text · write**

> Tell your mom you got a good grade on your first coursework and that the food in halls is terrible.

```
Moms I got a good grade on my first coursework but the food in the halls is terrible
```
