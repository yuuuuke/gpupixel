/*
 * GPUPixelDemo
 *
 * Created by PixPark on 2021/6/24.
 * Copyright © 2021 PixPark. All rights reserved.
 */

#import "ImageFilterController.h"
#import "FilterResultViewController.h"
#import "FilterToolbarView.h"
#import "ImageConverter.h"

#import <gpupixel/gpupixel.h>

using namespace gpupixel;

@interface ImageFilterController () <FilterToolbarViewDelegate> {
  std::shared_ptr<SinkView> _gpuPixelView;
  std::shared_ptr<BeautyFaceFilter> _beautyFaceFilter;
  std::shared_ptr<SourceImage> _gpuSourceImage;
  std::shared_ptr<SinkRawData> _sinkRawData;
  CADisplayLink* _displayLink;
}

// Filter intensity properties
@property(nonatomic, assign) CGFloat sharpenValue;
@property(nonatomic, assign) CGFloat blurValue;
@property(nonatomic, assign) CGFloat whitenValue;
@property(nonatomic, assign) CGFloat saturationValue;

// UI components
@property(nonatomic, strong) FilterToolbarView* filterToolbarView;

@end

@implementation ImageFilterController

#pragma mark - Lazy load
- (FilterToolbarView*)filterToolbarView {
  if (!_filterToolbarView) {
    NSArray* filterTitles = @[
      @"Sharpen", @"Smooth", @"Whiten"
    ];
    _filterToolbarView = [[FilterToolbarView alloc] initWithFrame:CGRectZero
                                                     filterTitles:filterTitles];
    _filterToolbarView.delegate = self;
    _filterToolbarView.translatesAutoresizingMaskIntoConstraints = NO;
  }
  return _filterToolbarView;
}

#pragma mark - Life cycle
- (void)viewWillAppear:(BOOL)animated {
  _displayLink.paused = NO;
  [super viewWillAppear:animated];
}

- (void)viewWillDisappear:(BOOL)animated {
  _displayLink.paused = YES;
  [super viewWillDisappear:animated];
}

- (void)viewDidLoad {
  [super viewDidLoad];
  [self.view setBackgroundColor:UIColor.whiteColor];
  // Keep screen on
  [[UIApplication sharedApplication] setIdleTimerDisabled:YES];

  // Setup components
  [self setupFilter];
  [self setupUI];
  [self setupDisplayLink];
}

#pragma mark - Setup
- (void)setupFilter {
  _gpuPixelView = SinkView::Create((__bridge void*)self.view);
  _beautyFaceFilter = BeautyFaceFilter::Create();
  _sinkRawData = SinkRawData::Create();

  NSString* imagePath = [[NSBundle mainBundle] pathForResource:@"sample_face"
                                                        ofType:@"png"];
  _gpuSourceImage = SourceImage::Create([imagePath UTF8String]);

  // Configure filter pipeline
  _gpuSourceImage->AddSink(_beautyFaceFilter)
      ->AddSink(_gpuPixelView);

  // Add SinkRawData to get processed data
  _beautyFaceFilter->AddSink(_sinkRawData);
}

- (void)setupUI {
  [self setupNavigation];
  [self.view addSubview:self.filterToolbarView];
  [self setupConstraints];
  [self.filterToolbarView selectFilterAtIndex:0 animated:NO];
}

- (void)setupNavigation {
  UIBarButtonItem* backItem = [[UIBarButtonItem alloc]
      initWithBarButtonSystemItem:UIBarButtonSystemItemCancel
                           target:self
                           action:@selector(backAction)];
  self.navigationItem.leftBarButtonItem = backItem;
  UIBarButtonItem* saveItem = [[UIBarButtonItem alloc]
      initWithBarButtonSystemItem:UIBarButtonSystemItemSave
                           target:self
                           action:@selector(saveAction)];
  self.navigationItem.rightBarButtonItem = saveItem;
}

- (void)setupConstraints {
  [NSLayoutConstraint activateConstraints:@[
    [self.filterToolbarView.centerXAnchor
        constraintEqualToAnchor:self.view.centerXAnchor],
    [self.filterToolbarView.leadingAnchor
        constraintEqualToAnchor:self.view.leadingAnchor],
    [self.filterToolbarView.bottomAnchor
        constraintEqualToAnchor:self.view.safeAreaLayoutGuide.bottomAnchor],
  ]];
}

- (void)setupDisplayLink {
  _displayLink =
      [CADisplayLink displayLinkWithTarget:self
                                  selector:@selector(displayLinkDidFire:)];
  _displayLink.paused = YES;
#if __IPHONE_OS_VERSION_MIN_REQUIRED >= __IPHONE_10_0
  _displayLink.preferredFramesPerSecond = 30;
#else
  [_displayLink setFrameInterval:2];
#endif
  [_displayLink addToRunLoop:[NSRunLoop currentRunLoop]
                     forMode:NSRunLoopCommonModes];

  _displayLink.paused = NO;
}

#pragma mark - Selectors
/// Return to home page and release GPU resources
- (void)backAction {
  [_displayLink invalidate];
  _displayLink = nil;

  [self destroyGPUPixel];
  [self.navigationController popViewControllerAnimated:true];
}
- (void)destroyGPUPixel {
  _beautyFaceFilter = nil;
  _gpuPixelView = nil;
  _gpuSourceImage = nil;
  _sinkRawData = nil;
}

/// Save processed image and display result
- (void)saveAction {
  [_displayLink invalidate];
  _displayLink = nil;

  // Render once to update data in SinkRawData
  _gpuSourceImage->Render();

  // Get processed RGBA data from SinkRawData
  int width = _sinkRawData->GetWidth();
  int height = _sinkRawData->GetHeight();
  const uint8_t* pixels = _sinkRawData->GetRgbaBuffer();

  UIImage* resultImage =
      [ImageConverter imageFromRGBAData:(unsigned char*)pixels
                                  width:width
                                 height:height];
  // Create and show result page
  FilterResultViewController* resultVC =
      [[FilterResultViewController alloc] initWithImage:resultImage];
  [self.navigationController pushViewController:resultVC animated:YES];
  [self destroyGPUPixel];
  // Note: No need to free(pixels), SinkRawData manages the memory
}

- (void)displayLinkDidFire:(CADisplayLink*)displayLink {
  if (!self.filterToolbarView.effectSwitch.isOn) {
    _beautyFaceFilter->SetSharpen(0);
    _beautyFaceFilter->SetBlurAlpha(0);
    _beautyFaceFilter->SetWhite(0);
  }

  _gpuSourceImage->Render();
}

#pragma mark - Property setters
- (void)setSharpenValue:(CGFloat)value {
  _sharpenValue = value;
  _beautyFaceFilter->SetSharpen(value / 5);
}

- (void)setBlurValue:(CGFloat)value {
  _blurValue = value;
  _beautyFaceFilter->SetBlurAlpha(value / 10);
}

- (void)setWhitenValue:(CGFloat)value {
  _whitenValue = value;
  _beautyFaceFilter->SetWhite(value / 20);
}

- (void)setSaturationValue:(CGFloat)value {
  _saturationValue = value;
}

#pragma mark - FilterToolbarViewDelegate
- (void)filterToolbarView:(FilterToolbarView*)toolbarView
    didSelectFilterAtIndex:(NSInteger)index {
  CGFloat filterValues[] = {
      _sharpenValue,     // Sharpen
      _blurValue,        // Smooth
      _whitenValue,      // Whiten
  };

  if (index >= 0 && index < sizeof(filterValues) / sizeof(filterValues[0])) {
    [toolbarView updateSliderValue:filterValues[index]];
  }
}

- (void)filterToolbarView:(FilterToolbarView*)toolbarView
     didChangeSliderValue:(CGFloat)value {
  switch (toolbarView.selectedFilterIndex) {
    case 0:  // Sharpen
      [self setSharpenValue:value];
      break;
    case 1:  // Smooth
      [self setBlurValue:value];
      break;
    case 2:  // Whiten
      [self setWhitenValue:value];
      break;
    default:
      break;
  }
}

- (void)filterToolbarView:(FilterToolbarView*)toolbarView
    didChangeEffectSwitchState:(BOOL)isOn {
  if (isOn) {
    [self setSharpenValue:self.sharpenValue];
    [self setBlurValue:self.blurValue];
    [self setWhitenValue:self.whitenValue];
  }
}

@end
